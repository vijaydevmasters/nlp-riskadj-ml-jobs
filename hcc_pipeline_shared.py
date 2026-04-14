"""
HCC Pipeline Shared Utilities

Common classes, data models, GCS utilities, Gemini client helper,
token tracking, static prompts, and LangGraph pipeline nodes shared
by the HCC inference pipeline (hcc_inference_langgraph.py).

Extracted from inference_langgraph.py so that hcc_inference_langgraph.py
no longer depends on that module.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, TypedDict
from concurrent.futures import ThreadPoolExecutor, as_completed

import google.auth
from google import genai
from google.genai.types import GenerateContentConfig

from config import CONFIG, GCP_LABELS
from hocr_parser import HOCRParser, Paragraph, PageStructure

try:
    from google.cloud import storage
except Exception:
    storage = None


# =============================================================================
# Static Prompts
# =============================================================================

_THREE_BUCKET_SYSTEM_PROMPT = '''You are an expert Medical Coder and Clinical Documentation Improvement (CDI) Specialist.
Your task is to classify a paragraph from a medical document. A paragraph can belong to MULTIPLE buckets.

### THREE-BUCKET CLASSIFICATION SYSTEM

**BUCKET 1: DIAGNOSIS** - Confirmed medical diagnoses
This bucket is for ACTUAL DIAGNOSES - conditions that a clinician has confirmed or documented as present.

✅ ACCEPT as DIAGNOSIS:
- Explicit diagnosis statements: "Type 2 Diabetes Mellitus", "Hypertension", "COPD"
- Assessment diagnoses: "Assessment: CHF exacerbation", "Dx: Pneumonia"
- Past medical history diagnoses: "PMH: Coronary artery disease", "History of stroke"
- Problem list items: "1. Diabetes 2. Hyperlipidemia 3. CKD Stage 3"
- ICD-10 coded conditions: "E11.9 - Type 2 DM", "I10 - Essential HTN"
- Diagnoses mentioned alongside treatment/monitoring (e.g., "Coronary artery disease - continue Crestor")

❌ REJECT - These are NOT diagnoses (classify as OTHER):
- **QUESTIONS**: "Do you have chest pain?", "Any history of diabetes?"
- **ANSWERS TO QUESTIONS**: "Yes", "No", "Sometimes", "2-3 times per week"
- **NEGATIONS**: "No chest pain", "Denies diabetes", "Negative for fever"
- **SYMPTOMS WITHOUT DIAGNOSIS**: "Patient complains of headache" (symptoms alone are not diagnoses)
- **NORMAL FINDINGS**: "Heart sounds normal", "Lungs clear to auscultation"
- **DIFFERENTIAL/RULE-OUTS**: "R/O pneumonia", "Consider MI" (not confirmed diagnoses)
- **FAMILY HISTORY**: "Mother had diabetes" (not patient's diagnosis)

**BUCKET 2: SUPPORT** - MEAT/TAMPER supporting evidence for risk adjustment
This bucket captures documentation that SUPPORTS diagnoses according to MEAT/TAMPER criteria:
- **M**onitor: Ongoing monitoring (vitals, labs, follow-up schedules)
- **E**valuate: Workup, tests ordered, evaluations performed  
- **A**ssess: Clinical assessment, status evaluation
- **T**reat: Active treatment (medications, procedures, therapies)
- **P**lan: Care plans, management strategies
- **R**eferral: Specialist referrals for the condition

SUPPORT includes:
- Medications: "Metformin 500mg BID", "Continue Lisinopril", "Start insulin"
- Lab Results: "A1c: 8.2%", "Creatinine 2.1", "eGFR 42"
- Vital Signs: "BP 180/110", "Weight 220 lbs"
- Surgical History: "s/p CABG 2019", "Post appendectomy"
- Treatment Notes: "Increase metformin dose", "Continue current regimen"
- Assessment Notes: "Diabetes well-controlled", "HTN improving"
- Care Plans: "Follow up in 3 months", "Refer to cardiology"
- Imaging Results: "CT shows nodule", "Echo EF 35%"

**BUCKET 3: OTHER** - Everything that is NOT a diagnosis or support
- Questions asked by clinician
- Patient's answers/responses
- Negations and denials
- Section headers: "Chief Complaint:", "Assessment:", "Visit Date:"
- Administrative text: Dates, signatures, page numbers, boilerplate
- Normal/negative findings: "Lungs clear", "No murmur", "WNL"

### CRITICAL: DUAL-CLASSIFICATION (BOTH diagnosis AND support)

⚠️ IMPORTANT: Many paragraphs contain BOTH a diagnosis AND supporting evidence!

Examples that should be classified as BOTH "diagnosis" AND "support":
- "Coronary artery disease - continue Crestor" → DIAGNOSIS (CAD) + SUPPORT (medication/Treat)
- "Type 2 Diabetes, A1c 7.2%, continue Metformin" → DIAGNOSIS (T2DM) + SUPPORT (lab/Treat)
- "Hypertension, BP 145/90, well-controlled on Lisinopril" → DIAGNOSIS (HTN) + SUPPORT (vitals/assessment/Treat)
- "COPD - stable, continue inhalers, pulmonology follow-up" → DIAGNOSIS (COPD) + SUPPORT (Treat/Plan/Referral)
- "Assessment: CHF exacerbation, start Lasix" → DIAGNOSIS (CHF) + SUPPORT (Treat)

If a paragraph mentions a diagnosis AND contains any MEAT/TAMPER supporting evidence, mark BOTH buckets as true.

### DECISION RULES:
1. **Negation Test**: If "no", "denies", "negative", "without" before a condition → NOT a diagnosis
2. **Question Test**: If phrased as a question → NOT a diagnosis
3. **Dual-Classification Test**: Does this paragraph have BOTH a diagnosis AND supporting evidence? → Mark BOTH as true
4. **If a diagnosis is mentioned with its treatment/monitoring/assessment** → BOTH diagnosis AND support

### MEAT/TAMPER CRITERIA IDENTIFICATION (when support=true)
Identify which criteria the paragraph satisfies:
- "Monitor" - Vitals, ongoing lab monitoring, follow-up tracking
- "Evaluate" - Test results, workup findings, evaluations
- "Assess" - Clinical assessments, status notes
- "Treat/Treatment" - Medications, procedures, therapies
- "Plan" - Care plans, management strategies
- "Referral" - Specialist referrals

### SUPPORT SOURCE TYPE (when support=true)
- "medications" - Drug names, prescriptions, dosages
- "lab_results" - Lab values, test results
- "vital_signs" - BP, weight, temperature, etc.
- "surgical_history" - Past surgeries, procedures
- "assessment" - Clinical assessment notes
- "plan" - Care plan notes
- "referral" - Referral notes
- "imaging" - Imaging/radiology results

---
Classify the paragraph provided by the user into the appropriate buckets.
Return JSON with your classification. Remember: a paragraph can be BOTH diagnosis AND support!
{
    "is_diagnosis": true | false,
    "is_support": true | false,
    "reasoning": "brief explanation",
    "meat_tamper_criteria": ["Monitor", "Treat", ...],
    "support_source_type": "medications" | "lab_results" | ...,
    "support_text": "extracted support evidence text"
}'''


_MEAT_TAMPER_SYSTEM_PROMPT = '''You are an expert medical coder determining if a DIAGNOSIS has MEAT/TAMPER supporting evidence for risk adjustment.

### MEAT/TAMPER CRITERIA FOR RISK ADJUSTMENT
For a diagnosis to be risk-adjustable (billable), there must be evidence that at least ONE of these criteria is met:

**MEAT Criteria:**
- **Monitor**: Ongoing monitoring (follow-up visits, vital signs tracking, lab monitoring)
- **Evaluate**: Workup, diagnostic tests, evaluations performed
- **Assess**: Clinical assessment of the condition's status
- **Treat**: Active treatment (medications, procedures, therapies)

**TAMPER Criteria (overlapping):**
- **Treatment**: Same as Treat - active treatment for the condition
- **Assessment**: Same as Assess - clinical assessment
- **Plan**: Care plan, management strategy for the condition
- **Referral**: Specialist referral for the condition

### YOUR TASK:
1. Determine if ANY of the support evidence relates to the diagnosis provided
2. Identify WHICH MEAT/TAMPER criteria are satisfied
3. For each criterion met, explain WHY the evidence supports this diagnosis

### EXAMPLES:
- Diagnosis: "Type 2 Diabetes" + Evidence: "Metformin 1000mg BID"
  → Treatment criterion met
  → clinical_reasoning: "Metformin is a first-line oral antidiabetic medication used to manage blood glucose levels in Type 2 Diabetes. Its presence in the medication list indicates active treatment of the diabetes diagnosis."

- Diagnosis: "CKD Stage 3" + Evidence: "Furosemide 40mg daily, Creatinine 2.1"
  → Treatment criterion met (Furosemide)
  → Evaluate criterion met (Creatinine lab)
  → clinical_reasoning for Treatment: "Furosemide is a loop diuretic commonly used to manage fluid overload and edema in CKD patients, indicating active treatment of the condition."
  → clinical_reasoning for Evaluate: "Creatinine 2.1 mg/dL is a kidney function test used to monitor CKD progression, demonstrating ongoing evaluation."

- Diagnosis: "Appendectomy history" + Evidence: "Metformin 500mg"
  → NO SUPPORT (unrelated)
  → clinical_reasoning: "Metformin is a diabetes medication with no clinical relationship to appendectomy history. No MEAT/TAMPER support found."

Return JSON:
{
    "has_support": true/false,
    "confidence": 0.0-1.0,
    "criteria_met": ["Treatment", "Monitor", ...],
    "evidence_details": {
        "Treatment": {
            "clinical_reasoning": "Detailed explanation of WHY the evidence supports this diagnosis for this criterion. Be specific about what medication/test/finding you found and how it relates to the diagnosis."
        },
        "Evaluate": {
            "clinical_reasoning": "..."
        }
    },
    "reasoning": "Overall summary of why this diagnosis has/lacks MEAT/TAMPER support"
}

**IMPORTANT:**
1. Only include criteria that are ACTUALLY supported by evidence RELATED to this specific diagnosis
2. Evidence must be clinically related (diabetes meds don't support COPD, thyroid meds don't support CKD)
3. In clinical_reasoning, be specific about WHAT evidence you found and HOW it supports the diagnosis
4. If no evidence relates to this diagnosis, has_support should be false'''


# =============================================================================
# Data Models
# =============================================================================

class ParagraphCategory(str, Enum):
    """Three-bucket classification for paragraphs"""
    DIAGNOSIS = "diagnosis"
    SUPPORT = "support"
    OTHER = "other"


class MeatTamperCriteria(str, Enum):
    """MEAT/TAMPER criteria for risk adjustment documentation"""
    MONITOR = "Monitor"
    EVALUATE = "Evaluate"
    ASSESS = "Assess"
    TREAT = "Treat"
    TREATMENT = "Treatment"
    ASSESSMENT = "Assessment"
    PLAN = "Plan"
    REFERRAL = "Referral"


@dataclass
class SupportParagraph:
    """A paragraph classified as MEAT/TAMPER support with criteria details"""
    paragraph: Paragraph
    page_number: int
    para_idx: int
    text: str
    page_width: int
    page_height: int
    meat_tamper_criteria: List[str]
    support_source_type: str
    classification_reasoning: str = ""


@dataclass
class ClassifiedParagraph:
    """A paragraph with its classification (for diagnosis bucket)"""
    paragraph: Paragraph
    page_number: int
    para_idx: int
    category: ParagraphCategory
    text: str
    page_width: int
    page_height: int
    classification_reasoning: str = ""
    has_meat_tamper_support: bool = False
    meat_tamper_criteria_met: Optional[List[str]] = None
    meat_tamper_evidence: Optional[Dict[str, Dict]] = None
    support_confidence: float = 0.0


@dataclass
class EvidenceSpan:
    """A span of text with hybrid search results and MEAT/TAMPER evidence"""
    span_id: str
    span_text: str
    page_number: int
    para_id: str
    start_word_idx: int
    end_word_idx: int
    coordinates: List[float]
    word_bboxes: List[List[int]]
    retrievals: List[Dict]
    is_valid: bool = False
    matched_dx_codes: Optional[List[Dict]] = None
    final_dx_code: str = ""
    final_dx_description: str = ""
    final_confidence: float = 0.0
    judge_reasoning: str = ""
    is_risk_adjustable: bool = False
    has_meat_tamper_support: bool = False
    meat_tamper_criteria_met: Optional[List[str]] = None
    meat_tamper_evidence: Optional[Dict[str, Dict]] = None
    no_support_reason: str = ""
    data_prep_confidence: float = 1.0


@dataclass
class IndividualDiagnosisSpan:
    """A single, extracted diagnosis entity from a diagnostic paragraph."""
    diagnosis_text: str
    page_number: int
    para_id: str
    para_idx: int
    start_word_idx: int
    end_word_idx: int
    coordinates: List[float]
    word_bboxes: List[List[int]]
    page_width: int
    page_height: int
    has_meat_tamper_support: bool = False
    meat_tamper_criteria_met: Optional[List[str]] = None
    meat_tamper_evidence: Optional[Dict] = None
    support_confidence: float = 0.0
    no_support_reason: str = ""


@dataclass
class PipelineOutput:
    """Final output of the pipeline"""
    chart_id: str
    processed_at: str
    total_pages: int
    total_paragraphs: int
    classification_summary: Dict[str, int]
    diagnosis_paragraphs: int
    total_spans: int
    valid_evidence_spans: int
    unique_codes: int
    evidence_spans: List[Dict]
    clinical_summary: Dict


# =============================================================================
# LangGraph State
# =============================================================================

class PipelineState(TypedDict):
    """State object for the LangGraph pipeline (MEAT/TAMPER Validation Mode)"""
    hocr_content: str
    chart_id: str
    verbose: bool
    track_token_usage: bool
    max_workers: int
    pages: Dict[int, PageStructure]
    all_paragraphs: List[Tuple[int, int, Paragraph, int, int]]
    diagnosis_paragraphs: List[ClassifiedParagraph]
    support_paragraphs: List[SupportParagraph]
    other_paragraphs: List[ClassifiedParagraph]
    correlated_diagnoses: List[ClassifiedParagraph]
    individual_diagnosis_spans: List[Any]
    evidence_spans: List[EvidenceSpan]
    validated_spans: List[EvidenceSpan]
    output: Optional[PipelineOutput]
    stats: Dict[str, Any]
    error: Optional[str]


# =============================================================================
# GCS I/O Utilities
# =============================================================================

def is_gcs_uri(uri: str) -> bool:
    return uri.startswith("gs://")


def parse_gcs_uri(uri: str) -> Tuple[str, str]:
    m = re.match(r"^gs://([^/]+)/(.+)$", uri)
    if not m:
        raise ValueError(f"Invalid GCS URI: {uri}")
    return m.group(1), m.group(2)


def gcs_read_text(uri: str, encoding: str = "utf-8") -> str:
    if not is_gcs_uri(uri):
        with open(uri, "r", encoding=encoding) as f:
            return f.read()
    if storage is None:
        raise RuntimeError("google-cloud-storage is required to read from GCS.")
    bucket, key = parse_gcs_uri(uri)
    client = storage.Client()
    return client.bucket(bucket).blob(key).download_as_text(encoding=encoding)


def extract_chart_id_from_path(uri: str) -> str:
    """
    Extract chart ID from file path/URI.

    Handles various hOCR file naming patterns:
    - chart_id_hocr.txt (GCS pattern)
    - chart_id.hocr
    - chart_id.hcor
    - chart_id_hocr
    """
    name = uri.split("/")[-1]

    if name.endswith("_hocr.txt"):
        return name[:-9]
    if name.endswith(".hocr.txt"):
        return name[:-9]
    if name.endswith(".hocr"):
        return name[:-5]
    if name.endswith(".hcor"):
        return name[:-5]
    if name.endswith(".txt"):
        return name[:-4]
    return name


# =============================================================================
# Gemini Client Initialization
# =============================================================================

def get_gemini_client():
    """Initialize and return Gemini client via Vertex AI"""
    try:
        _, project = google.auth.default()
        if project:
            logging.info(f"Using GCP project from auth: {project}")
    except Exception:
        project = None

    if not project:
        try:
            endpoint = CONFIG.MEDGEMMA_ENDPOINT
            if endpoint and endpoint.startswith("projects/"):
                parts = endpoint.split("/")
                if len(parts) >= 2:
                    project = parts[1]
                    logging.info(f"Using project from MEDGEMMA_ENDPOINT: {project}")
        except Exception:
            pass

    if not project:
        raise RuntimeError("Could not determine GCP project")

    location = "us-central1"
    try:
        endpoint = CONFIG.MEDGEMMA_ENDPOINT
        if endpoint and "/locations/" in endpoint:
            parts = endpoint.split("/")
            loc_idx = parts.index("locations") + 1
            if loc_idx < len(parts):
                location = parts[loc_idx]
    except Exception:
        pass

    return genai.Client(
        vertexai=True,
        project=project,
        location=location,
    )


# =============================================================================
# Token Usage Tracking
# =============================================================================

def _extract_token_usage(res) -> Dict[str, int]:
    """Extract input/output/cached token counts from a Gemini generate_content response."""
    input_tokens = 0
    output_tokens = 0
    cached_tokens = 0
    try:
        if hasattr(res, 'usage_metadata') and res.usage_metadata:
            input_tokens = getattr(res.usage_metadata, 'prompt_token_count', 0) or 0
            output_tokens = getattr(res.usage_metadata, 'candidates_token_count', 0) or 0
            cached_tokens = getattr(res.usage_metadata, 'cached_content_token_count', 0) or 0
    except Exception:
        pass
    return {"input_tokens": input_tokens, "output_tokens": output_tokens, "cached_tokens": cached_tokens}


def _new_token_usage_record() -> Dict:
    """Return a fresh per-node token usage accumulator."""
    return {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}


def _compute_peak_tokens_per_sec(call_records: List[Dict]) -> float:
    """
    Compute peak tokens/second across a set of overlapping parallel LLM calls.

    Uses a sweep-line over all call intervals:
      - Each call contributes `total_tokens / duration` tokens/sec while it is active.
      - The peak is the maximum sum of rates at any instant in time.

    This reflects the maximum concurrent GSU-weighted token demand sent to Vertex AI.
    The caller is responsible for storing GSU-weighted token counts in each record:
        gsu_tokens = fresh_input * 1.0 + cached_input * 0.1 + output * 4.0

    Args:
        call_records: list of dicts, each with:
            {start_time: float, end_time: float, total_tokens: float}  ← GSU-weighted

    Returns:
        Peak tokens/second (rounded to 1 decimal place).
    """
    if not call_records:
        return 0.0

    events: List[Tuple[float, float]] = []
    for rec in call_records:
        duration = rec["end_time"] - rec["start_time"]
        if duration <= 0:
            continue
        rate = rec["total_tokens"] / duration
        events.append((rec["start_time"], +rate))
        events.append((rec["end_time"], -rate))

    if not events:
        return 0.0

    events.sort(key=lambda x: x[0])

    current_rate = 0.0
    peak_rate = 0.0
    for _, delta in events:
        current_rate += delta
        if current_rate > peak_rate:
            peak_rate = current_rate

    return round(peak_rate, 1)


# =============================================================================
# Gemini Retry Helper
# =============================================================================

def _classify_transient_error(err: str) -> Optional[str]:
    """Return a human-readable error category if transient, else None."""
    err_upper = err.upper()
    if "429" in err or "RESOURCE_EXHAUSTED" in err_upper:
        return "429 RESOURCE_EXHAUSTED (rate limit)"
    if "UNEXPECTED_EOF" in err_upper or ("SSL" in err_upper and "EOF" in err_upper):
        return "SSL UNEXPECTED_EOF (TLS connection dropped)"
    if "503" in err or "SERVICEUNAVAILABLE" in err_upper:
        return "503 SERVICE_UNAVAILABLE (backend overload)"
    if "SERVERDISCONNECTED" in err_upper:
        return "ServerDisconnected (connection lost)"
    return None


def _call_with_retry(fn, max_retries: int = 3, base_wait: float = 5.0):
    """
    Call fn() with exponential backoff on transient Gemini errors:
      - 429 / RESOURCE_EXHAUSTED (rate limiting)
      - SSL: UNEXPECTED_EOF_WHILE_READING (TLS connection drop)
      - ServiceUnavailable / 503 (backend overload)
      - ServerDisconnected (connection lost)

    Retry schedule (base_wait=5s default):
      Attempt 1 fails → wait  5s → retry
      Attempt 2 fails → wait 10s → retry
      Attempt 3 fails → wait 20s → retry
      Attempt 4 fails → raises the original exception

    Non-transient errors (400, 401, 403, etc.) are re-raised immediately.
    """
    _logger = logging.getLogger(__name__)
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            err = str(e)
            error_category = _classify_transient_error(err)
            if error_category and attempt < max_retries:
                wait = base_wait * (2 ** attempt)
                _logger.warning(
                    f"[RETRY {attempt + 1}/{max_retries}] {error_category} — "
                    f"waiting {wait:.0f}s before retry. Detail: {err[:150]}"
                )
                time.sleep(wait)
            else:
                if error_category:
                    _logger.error(
                        f"[RETRY EXHAUSTED] {error_category} — "
                        f"all {max_retries} retries failed. Detail: {err[:150]}"
                    )
                raise


# =============================================================================
# RegionalLLMManager — Multi-Region 429 Fallback
# =============================================================================

class RegionalLLMManager:
    """
    Multi-region LLM fallback manager for 429 RESOURCE_EXHAUSTED errors.

    Fallback chain (per individual LLM call):
      Tier 1: Standard call in primary region with explicit cache
      Tier 2: Standard call in secondary region with explicit cache   (on 429)
      Tier 3: Pay-as-you-go call in primary region with cache        (on 429)
      Tier 4: Pay-as-you-go call in secondary region with cache      (on 429)
      Tier 5: Exponential backoff pay-as-you-go in secondary region  (on 429)

    Each new call starts from Tier 1 — fallback is per-call, not sticky.
    Non-429 transient errors (SSL, 503) are retried within each tier.
    """

    _TIERS = [
        {"region_key": "primary",   "priority": False, "backoff": False},
        {"region_key": "secondary", "priority": False, "backoff": False},
        {"region_key": "primary",   "priority": True,  "backoff": False},
        {"region_key": "secondary", "priority": True,  "backoff": False},
        {"region_key": "secondary", "priority": True,  "backoff": True},
    ]

    def __init__(
        self,
        model: str,
        system_prompt: str,
        primary_region: str,
        secondary_region: str,
        ttl: str = "86400s",
        verbose: bool = False,
    ):
        self._model = model
        self._system_prompt = system_prompt
        self._primary_region = primary_region
        self._secondary_region = secondary_region
        self._ttl = ttl
        self._verbose = verbose
        self._logger = logging.getLogger(__name__)

        self._lock = threading.Lock()
        self._clients: Dict[tuple, Any] = {}
        self._caches: Dict[str, Any] = {}
        self._cache_names: Dict[str, Optional[str]] = {}

        try:
            _, project = google.auth.default()
        except Exception:
            project = None
        if not project:
            raise RuntimeError("Could not determine GCP project from google.auth.default()")
        self._project = project

        primary_client = self._create_client(self._primary_region, priority=False)
        self._clients[(self._primary_region, False)] = primary_client

        try:
            cache = primary_client.caches.create(
                model=self._model,
                config={"system_instruction": self._system_prompt, "ttl": self._ttl},
            )
            self._caches[self._primary_region] = cache
            self._cache_names[self._primary_region] = cache.name
            if verbose:
                self._logger.info(
                    f"  [CACHE] Primary region cache created: {cache.name} ({self._primary_region})"
                )
        except Exception as e:
            self._logger.warning(
                f"  [CACHE] Could not create primary cache ({self._primary_region}): {e}"
            )
            self._cache_names[self._primary_region] = None

    # ── client helpers ────────────────────────────────────────────────────

    def _create_client(self, region: str, priority: bool):
        return genai.Client(vertexai=True, project=self._project, location=region)

    def _get_client(self, region: str, priority: bool):
        key = (region, priority)
        if key not in self._clients:
            with self._lock:
                if key not in self._clients:
                    self._clients[key] = self._create_client(region, priority)
        return self._clients[key]

    # ── cache helpers ─────────────────────────────────────────────────────

    def _get_cache_name(self, region: str) -> Optional[str]:
        if region not in self._cache_names:
            with self._lock:
                if region not in self._cache_names:
                    client = self._get_client(region, False)
                    try:
                        cache = client.caches.create(
                            model=self._model,
                            config={
                                "system_instruction": self._system_prompt,
                                "ttl": self._ttl,
                            },
                        )
                        self._caches[region] = cache
                        self._cache_names[region] = cache.name
                        if self._verbose:
                            self._logger.info(
                                f"  [CACHE] Secondary region cache created: "
                                f"{cache.name} ({region})"
                            )
                    except Exception as e:
                        self._logger.warning(
                            f"  [CACHE] Could not create cache for {region}: {e}"
                        )
                        self._cache_names[region] = None
        return self._cache_names.get(region)

    # ── error classification ──────────────────────────────────────────────

    @staticmethod
    def _is_429(e: Exception) -> bool:
        err = str(e)
        return "429" in err or "RESOURCE_EXHAUSTED" in err.upper()

    @staticmethod
    def _is_cache_error(e: Exception) -> bool:
        err = str(e)
        return "400" in err or "INVALID_ARGUMENT" in err.upper()

    # ── per-tier call with non-429 retry ──────────────────────────────────

    def _attempt_call(
        self, client, contents, config,
        retry_429: bool = False,
        max_retries: int = 2,
        base_wait: float = 5.0,
    ):
        """Retry non-429 transient errors within a single tier."""
        for attempt in range(max_retries + 1):
            try:
                return client.models.generate_content(
                    model=self._model, contents=contents, config=config,
                )
            except Exception as e:
                err = str(e)
                is_429 = self._is_429(e)
                error_category = _classify_transient_error(err)

                if is_429 and not retry_429:
                    raise

                if error_category and attempt < max_retries:
                    wait = base_wait * (2 ** attempt)
                    self._logger.warning(
                        f"[RETRY {attempt + 1}/{max_retries}] {error_category} — "
                        f"waiting {wait:.0f}s. Detail: {err[:150]}"
                    )
                    time.sleep(wait)
                else:
                    raise

    # ── main entry point ──────────────────────────────────────────────────

    def _resolve_region(self, region_key: str) -> str:
        return self._primary_region if region_key == "primary" else self._secondary_region

    def generate_with_fallback(self, contents, config_factory):
        """
        Execute an LLM call with the full multi-region 429 fallback chain.

        Parameters
        ----------
        contents : str
            The user content / prompt to send.
        config_factory : callable(cache_name: str | None) -> GenerateContentConfig
            Builds the GenerateContentConfig.  Receives the explicit-cache
            resource name for the current tier's region (or ``None`` if no
            cache is available).

        Returns
        -------
        The ``generate_content`` response object.
        """
        last_error: Optional[Exception] = None

        for tier_idx, tier in enumerate(self._TIERS):
            is_last = tier_idx == len(self._TIERS) - 1
            region = self._resolve_region(tier["region_key"])
            is_priority = tier["priority"]
            use_backoff = tier["backoff"]

            client = self._get_client(region, is_priority)
            cache_name = self._get_cache_name(region)
            config = config_factory(cache_name)

            tier_desc = (
                f"{region}/{'paygo' if is_priority else 'standard'}"
                + ("/backoff" if use_backoff else "")
            )

            try:
                result = self._attempt_call(
                    client, contents, config,
                    retry_429=use_backoff,
                    max_retries=5 if use_backoff else 2,
                    base_wait=10.0 if use_backoff else 5.0,
                )
                if tier_idx > 0:
                    self._logger.info(
                        f"[FALLBACK OK] Succeeded at tier {tier_idx + 1} ({tier_desc})"
                    )
                return result

            except Exception as e:
                last_error = e

                # Cache expired/invalid → retry without cache in same tier
                if cache_name and self._is_cache_error(e):
                    self._logger.warning(
                        f"[CACHE FALLBACK] Cache expired/invalid in {region} — "
                        f"retrying without cache. Error: {str(e)[:200]}"
                    )
                    try:
                        config_no_cache = config_factory(None)
                        result = self._attempt_call(
                            client, contents, config_no_cache,
                            retry_429=use_backoff,
                            max_retries=5 if use_backoff else 2,
                            base_wait=10.0 if use_backoff else 5.0,
                        )
                        if tier_idx > 0:
                            self._logger.info(
                                f"[FALLBACK OK] Succeeded at tier {tier_idx + 1} "
                                f"({tier_desc}, no cache)"
                            )
                        return result
                    except Exception as e2:
                        last_error = e2
                        if self._is_429(e2) and not is_last:
                            self._logger.warning(
                                f"[TIER {tier_idx + 1}/{len(self._TIERS)}] "
                                f"429 RESOURCE_EXHAUSTED in {tier_desc} — "
                                f"escalating to tier {tier_idx + 2}"
                            )
                            continue
                        raise

                # 429 → escalate to next tier
                if self._is_429(e) and not is_last:
                    self._logger.warning(
                        f"[TIER {tier_idx + 1}/{len(self._TIERS)}] "
                        f"429 RESOURCE_EXHAUSTED in {tier_desc} — "
                        f"escalating to tier {tier_idx + 2}"
                    )
                    continue

                raise

        if last_error is not None:
            raise last_error
        raise RuntimeError("All fallback tiers exhausted")

    # ── cleanup ───────────────────────────────────────────────────────────

    @property
    def primary_cache_name(self) -> Optional[str]:
        """Cache resource name in the primary region (for logging/debugging)."""
        return self._cache_names.get(self._primary_region)

    def close(self):
        """Delete all explicit caches across all regions."""
        for region, cache in list(self._caches.items()):
            try:
                client = self._get_client(region, False)
                client.caches.delete(cache.name)
                if self._verbose:
                    self._logger.info(
                        f"  [CACHE] Cache deleted: {cache.name} ({region})"
                    )
            except Exception:
                pass
        self._caches.clear()
        self._cache_names.clear()


# =============================================================================
# Helper: Three-Bucket Paragraph Classification
# =============================================================================

def _classify_paragraph_three_buckets(
    manager: RegionalLLMManager,
    paragraph_text: str,
    call_records: Optional[List] = None,
) -> Dict:
    """
    Classify a single paragraph into one or more of THREE buckets using LLM.

    Uses RegionalLLMManager for multi-region 429 fallback.
    """
    schema = {
        "type": "object",
        "properties": {
            "is_diagnosis": {"type": "boolean"},
            "is_support": {"type": "boolean"},
            "reasoning": {"type": "string"},
            "meat_tamper_criteria": {
                "type": "array",
                "items": {"type": "string", "enum": ["Monitor", "Evaluate", "Assess", "Treat", "Treatment", "Plan", "Referral"]}
            },
            "support_source_type": {
                "type": "string",
                "enum": ["medications", "lab_results", "vital_signs", "surgical_history", "assessment", "plan", "referral", "imaging", ""]
            },
            "support_text": {
                "type": "string",
                "description": "When is_support=true, extract ONLY the specific supporting evidence text"
            }
        },
        "required": ["is_diagnosis", "is_support", "reasoning", "meat_tamper_criteria", "support_source_type", "support_text"]
    }

    def config_factory(cache_name):
        if cache_name:
            return GenerateContentConfig(
                cached_content=cache_name,
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.1,
                max_output_tokens=CONFIG.MAX_OUTPUT_TOKENS,
                labels=GCP_LABELS,
            )
        return GenerateContentConfig(
            system_instruction=_THREE_BUCKET_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.1,
            max_output_tokens=CONFIG.MAX_OUTPUT_TOKENS,
            labels=GCP_LABELS,
        )

    contents = f"Classify this paragraph:\n\n{paragraph_text}"

    try:
        _t0 = time.time() if call_records is not None else 0.0
        res = manager.generate_with_fallback(contents, config_factory)
        _t1 = time.time() if call_records is not None else 0.0

        token_usage = _extract_token_usage(res)

        if call_records is not None:
            _fresh = token_usage["input_tokens"] - token_usage["cached_tokens"]
            _gsu = (_fresh * CONFIG.GSU_WEIGHT_FRESH_INPUT
                    + token_usage["cached_tokens"] * CONFIG.GSU_WEIGHT_CACHED_INPUT
                    + token_usage["output_tokens"] * CONFIG.GSU_WEIGHT_OUTPUT)
            call_records.append({
                "start_time": _t0,
                "end_time": _t1,
                "total_tokens": _gsu,
            })

        if res.parsed and isinstance(res.parsed, dict):
            is_diagnosis = res.parsed.get("is_diagnosis", False)
            is_support = res.parsed.get("is_support", False)

            if is_diagnosis:
                bucket = "diagnosis"
            elif is_support:
                bucket = "support"
            else:
                bucket = "other"

            return {
                "bucket": bucket,
                "is_diagnosis": is_diagnosis,
                "is_support": is_support,
                "is_dual": is_diagnosis and is_support,
                "reasoning": res.parsed.get("reasoning", ""),
                "meat_tamper_criteria": res.parsed.get("meat_tamper_criteria", []),
                "support_source_type": res.parsed.get("support_source_type", ""),
                "input_tokens": token_usage["input_tokens"],
                "output_tokens": token_usage["output_tokens"],
                "cached_tokens": token_usage["cached_tokens"],
            }

        return {"bucket": "other", "is_diagnosis": False, "is_support": False, "is_dual": False, "reasoning": "Could not parse response", "meat_tamper_criteria": [], "support_source_type": "", "input_tokens": token_usage["input_tokens"], "output_tokens": token_usage["output_tokens"], "cached_tokens": token_usage["cached_tokens"]}

    except Exception as e:
        logging.error(f"Classification error: {e}")
        return {"bucket": "other", "is_diagnosis": False, "is_support": False, "is_dual": False, "reasoning": f"Error: {str(e)}", "meat_tamper_criteria": [], "support_source_type": "", "input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}


# =============================================================================
# Helper: MEAT/TAMPER Correlation
# =============================================================================

def _correlate_diagnosis_with_meat_tamper(
    manager: RegionalLLMManager,
    diagnosis_text: str,
    support_paragraphs: List[SupportParagraph],
) -> Dict:
    """
    Use LLM to check if a diagnosis has MEAT/TAMPER supporting evidence.

    Uses RegionalLLMManager for multi-region 429 fallback.
    """
    if not support_paragraphs:
        return {
            "has_support": False,
            "confidence": 0.0,
            "criteria_met": [],
            "evidence_details": {},
            "reasoning": "No MEAT/TAMPER support paragraphs available in chart",
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
        }

    evidence_list = []
    for i, sp in enumerate(support_paragraphs):
        criteria_str = ", ".join(sp.meat_tamper_criteria) if sp.meat_tamper_criteria else "General"
        evidence_list.append(
            f"[{i+1}] (Page {sp.page_number}, {sp.support_source_type}, Criteria: {criteria_str})\n"
            f'    "{sp.text}"'
        )

    evidence_text = "\n\n".join(evidence_list)
    user_content = (
        f'### DIAGNOSIS TO EVALUATE:\n"{diagnosis_text}"\n\n'
        f'### SUPPORT EVIDENCE FOUND IN CHART:\n{evidence_text}'
    )

    schema = {
        "type": "object",
        "properties": {
            "has_support": {"type": "boolean"},
            "confidence": {"type": "number"},
            "criteria_met": {
                "type": "array",
                "items": {"type": "string", "enum": ["Monitor", "Evaluate", "Assess", "Treat", "Treatment", "Assessment", "Plan", "Referral"]}
            },
            "evidence_details": {
                "type": "object",
                "description": "For each criterion in criteria_met, provide clinical_reasoning"
            },
            "reasoning": {"type": "string"}
        },
        "required": ["has_support", "confidence", "criteria_met", "evidence_details", "reasoning"]
    }

    def config_factory(cache_name):
        if cache_name:
            return GenerateContentConfig(
                cached_content=cache_name,
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.1,
                max_output_tokens=CONFIG.MAX_OUTPUT_TOKENS,
                labels=GCP_LABELS,
            )
        return GenerateContentConfig(
            system_instruction=_MEAT_TAMPER_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.1,
            max_output_tokens=CONFIG.MAX_OUTPUT_TOKENS,
            labels=GCP_LABELS,
        )

    try:
        res = manager.generate_with_fallback(user_content, config_factory)

        token_usage = _extract_token_usage(res)

        if res.parsed and isinstance(res.parsed, dict):
            return {
                "has_support": res.parsed.get("has_support", False),
                "confidence": float(res.parsed.get("confidence", 0.0)),
                "criteria_met": res.parsed.get("criteria_met", []),
                "evidence_details": res.parsed.get("evidence_details", {}),
                "reasoning": res.parsed.get("reasoning", ""),
                "input_tokens": token_usage["input_tokens"],
                "output_tokens": token_usage["output_tokens"],
                "cached_tokens": token_usage["cached_tokens"],
            }

        return {
            "has_support": False,
            "confidence": 0.0,
            "criteria_met": [],
            "evidence_details": {},
            "reasoning": "Could not parse LLM response",
            "input_tokens": token_usage["input_tokens"],
            "output_tokens": token_usage["output_tokens"],
            "cached_tokens": token_usage["cached_tokens"],
        }

    except Exception as e:
        logging.error(f"MEAT/TAMPER correlation LLM error: {e}")
        return {
            "has_support": False,
            "confidence": 0.0,
            "criteria_met": [],
            "evidence_details": {},
            "reasoning": f"Error: {str(e)}",
            "input_tokens": 0,
            "output_tokens": 0,
            "cached_tokens": 0,
        }


# =============================================================================
# Node 1: Parse hOCR
# =============================================================================

def parse_hocr_node(state: PipelineState) -> PipelineState:
    """Parse hOCR content into pages and paragraphs"""
    logger = logging.getLogger(__name__)
    verbose = state.get("verbose", False)

    if verbose:
        logger.info("=" * 60)
        logger.info("NODE 1: Parsing hOCR content")
        logger.info("=" * 60)

    try:
        parser = HOCRParser()
        pages = parser.parse_hocr(state["hocr_content"])

        total_pages = len(pages)
        total_paragraphs = sum(len(p.paragraphs) for p in pages.values())

        if verbose:
            logger.info(f"  Parsed {total_pages} pages, {total_paragraphs} paragraphs")

        all_paragraphs = []
        for page_no, page in pages.items():
            for para_idx, para in enumerate(page.paragraphs):
                if para.text and para.text.strip():
                    all_paragraphs.append((
                        page_no, para_idx, para,
                        page.page_width, page.page_height
                    ))

        state["pages"] = pages
        state["all_paragraphs"] = all_paragraphs
        state["stats"] = {
            "total_pages": total_pages,
            "total_paragraphs": total_paragraphs,
            "paragraphs_with_text": len(all_paragraphs)
        }

        return state

    except Exception as e:
        logger.error(f"Failed to parse hOCR: {e}")
        state["error"] = str(e)
        return state


# =============================================================================
# Node 2: Classify Paragraphs into 3 Buckets (DIAGNOSIS, SUPPORT, OTHER)
# =============================================================================

def classify_paragraphs_node(state: PipelineState) -> PipelineState:
    """Classify all paragraphs into 3 buckets: DIAGNOSIS, SUPPORT, OTHER"""
    logger = logging.getLogger(__name__)
    verbose = state.get("verbose", False)
    n_workers = state.get("max_workers", 10)

    if verbose:
        logger.info("=" * 60)
        logger.info("NODE 2: Classifying paragraphs into 3 buckets (DIAGNOSIS, SUPPORT, OTHER)")
        logger.info("=" * 60)

    if state.get("error"):
        return state

    _manager: Optional[RegionalLLMManager] = None

    try:
        all_paragraphs = state["all_paragraphs"]

        diagnosis_paragraphs = []
        support_paragraphs = []
        other_paragraphs = []

        bucket_counts = {"diagnosis": 0, "support": 0, "other": 0}
        meat_tamper_counts = {"Monitor": 0, "Evaluate": 0, "Assess": 0, "Treat": 0, "Treatment": 0, "Plan": 0, "Referral": 0}
        support_source_counts = {}

        _manager = RegionalLLMManager(
            model=CONFIG.VERTEX_GEMINI_MODEL,
            system_prompt=_THREE_BUCKET_SYSTEM_PROMPT,
            primary_region=CONFIG.LLM_PRIMARY_REGION,
            secondary_region=CONFIG.LLM_SECONDARY_REGION,
            verbose=verbose,
        )

        # Only collect per-call timing intervals when token tracking is enabled.
        # None signals the LLM function to skip all timing — zero overhead in prod.
        # list.append() is thread-safe in CPython (GIL) — no lock needed.
        _classify_call_records = [] if state.get("track_token_usage", False) else None

        def classify_single(item):
            page_no, para_idx, para, pw, ph = item
            result = _classify_paragraph_three_buckets(
                manager=_manager,
                paragraph_text=para.text,
                call_records=_classify_call_records,
            )
            return {
                "page_no": page_no,
                "para_idx": para_idx,
                "para": para,
                "pw": pw,
                "ph": ph,
                "classification": result
            }

        if verbose:
            logger.info(f"  Classifying {len(all_paragraphs)} paragraphs (workers={n_workers})...")

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(classify_single, item): idx
                      for idx, item in enumerate(all_paragraphs)}

            results = [None] * len(all_paragraphs)
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    results[idx] = future.result()
                except Exception as e:
                    logger.error(f"Failed to classify paragraph {idx}: {e}")
                    page_no, para_idx, para, pw, ph = all_paragraphs[idx]
                    results[idx] = {
                        "page_no": page_no,
                        "para_idx": para_idx,
                        "para": para,
                        "pw": pw,
                        "ph": ph,
                        "classification": {"bucket": "other", "is_diagnosis": False, "is_support": False, "is_dual": False, "reasoning": "Classification failed", "meat_tamper_criteria": [], "support_source_type": ""}
                    }

            dual_count = 0

            for result in results:
                if result is None:
                    continue

                classification = result["classification"]
                bucket = classification["bucket"]
                is_dual = classification.get("is_dual", False)
                is_support = classification.get("is_support", False)
                bucket_counts[bucket] += 1

                if is_dual:
                    dual_count += 1

                if bucket == "diagnosis":
                    diag_para = ClassifiedParagraph(
                        paragraph=result["para"],
                        page_number=result["page_no"],
                        para_idx=result["para_idx"],
                        category=ParagraphCategory.DIAGNOSIS,
                        text=result["para"].text,
                        page_width=result["pw"],
                        page_height=result["ph"],
                        classification_reasoning=classification["reasoning"]
                    )
                    diagnosis_paragraphs.append(diag_para)

                    if is_dual or is_support:
                        meat_criteria = classification.get("meat_tamper_criteria", [])
                        source_type = classification.get("support_source_type", "")
                        support_text = classification.get("support_text", "") or result["para"].text

                        for criterion in meat_criteria:
                            if criterion in meat_tamper_counts:
                                meat_tamper_counts[criterion] += 1

                        if source_type:
                            support_source_counts[source_type] = support_source_counts.get(source_type, 0) + 1

                        support_paragraphs.append(SupportParagraph(
                            paragraph=result["para"],
                            page_number=result["page_no"],
                            para_idx=result["para_idx"],
                            text=support_text,
                            page_width=result["pw"],
                            page_height=result["ph"],
                            meat_tamper_criteria=meat_criteria,
                            support_source_type=source_type,
                            classification_reasoning=classification["reasoning"] + " [DUAL: Also contains diagnosis]"
                        ))

                elif bucket == "support":
                    meat_criteria = classification.get("meat_tamper_criteria", [])
                    source_type = classification.get("support_source_type", "")
                    support_text = classification.get("support_text", "") or result["para"].text

                    for criterion in meat_criteria:
                        if criterion in meat_tamper_counts:
                            meat_tamper_counts[criterion] += 1

                    if source_type:
                        support_source_counts[source_type] = support_source_counts.get(source_type, 0) + 1

                    support_paragraphs.append(SupportParagraph(
                        paragraph=result["para"],
                        page_number=result["page_no"],
                        para_idx=result["para_idx"],
                        text=support_text,
                        page_width=result["pw"],
                        page_height=result["ph"],
                        meat_tamper_criteria=meat_criteria,
                        support_source_type=source_type,
                        classification_reasoning=classification["reasoning"]
                    ))

                else:
                    other_paragraphs.append(ClassifiedParagraph(
                        paragraph=result["para"],
                        page_number=result["page_no"],
                        para_idx=result["para_idx"],
                        category=ParagraphCategory.OTHER,
                        text=result["para"].text,
                        page_width=result["pw"],
                        page_height=result["ph"],
                        classification_reasoning=classification["reasoning"]
                    ))

        if verbose:
            logger.info(f"  Classification complete:")
            logger.info(f"    - DIAGNOSIS: {bucket_counts['diagnosis']} (including {dual_count} dual-classified)")
            logger.info(f"    - SUPPORT: {bucket_counts['support']} (+ {dual_count} from dual-classified diagnoses)")
            logger.info(f"    - OTHER: {bucket_counts['other']}")
            logger.info(f"    - DUAL (both diagnosis + support): {dual_count}")

        state["diagnosis_paragraphs"] = diagnosis_paragraphs
        state["support_paragraphs"] = support_paragraphs
        state["other_paragraphs"] = other_paragraphs
        state["stats"]["classification_summary"] = bucket_counts
        state["stats"]["meat_tamper_breakdown"] = {k: v for k, v in meat_tamper_counts.items() if v > 0}
        state["stats"]["support_sources"] = support_source_counts

        if state.get("track_token_usage", False):
            classify_tokens = _new_token_usage_record()
            for result in results:
                if result is None:
                    continue
                cls = result["classification"]
                classify_tokens["calls"] += 1
                classify_tokens["input_tokens"] += cls.get("input_tokens", 0)
                classify_tokens["output_tokens"] += cls.get("output_tokens", 0)
                classify_tokens["cached_tokens"] += cls.get("cached_tokens", 0)
            classify_tokens["peak_tokens_per_sec"] = _compute_peak_tokens_per_sec(_classify_call_records or [])

            if "token_usage" not in state["stats"]:
                state["stats"]["token_usage"] = {}
            state["stats"]["token_usage"]["classify_paragraphs"] = classify_tokens

        return state

    except Exception as e:
        logger.error(f"Classification failed: {e}")
        state["error"] = str(e)
        return state

    finally:
        if _manager is not None:
            _manager.close()


# =============================================================================
# Node 4 (full mode): MEAT/TAMPER Correlation
# =============================================================================

def meat_tamper_correlation_node(state: PipelineState) -> PipelineState:
    """
    Node 4 (full mode): MEAT/TAMPER correlation for every individual diagnosis span.

    Runs AFTER extract_diagnosis_spans_node so each IndividualDiagnosisSpan (one
    diagnosis) is correlated independently with the SUPPORT bucket paragraphs.
    """
    logger = logging.getLogger(__name__)
    verbose = state.get("verbose", False)
    n_workers = state.get("max_workers", 10)

    if verbose:
        logger.info("=" * 60)
        logger.info("NODE 4: MEAT/TAMPER Correlation (per individual diagnosis span)")
        logger.info("=" * 60)

    if state.get("error"):
        return state

    _mt_manager: Optional[RegionalLLMManager] = None

    try:
        individual_spans: List[IndividualDiagnosisSpan] = state.get("individual_diagnosis_spans", [])
        support_paragraphs = state.get("support_paragraphs", [])

        if verbose:
            logger.info(f"  Individual diagnosis spans to correlate: {len(individual_spans)}")
            logger.info(f"  Support paragraphs available: {len(support_paragraphs)}")

        if not individual_spans:
            logger.warning("  No individual diagnosis spans to correlate")
            state["stats"]["meat_tamper_correlation"] = {
                "total_diagnoses": 0, "with_support": 0, "without_support": 0,
                "support_rate": 0.0, "criteria_counts": {},
            }
            return state

        spans_with_support = 0
        spans_without_support = 0
        criteria_met_counts: Dict[str, int] = {}
        _track_tokens = state.get("track_token_usage", False)
        correlation_tokens = _new_token_usage_record() if _track_tokens else None

        _mt_manager = RegionalLLMManager(
            model=CONFIG.VERTEX_GEMINI_MODEL,
            system_prompt=_MEAT_TAMPER_SYSTEM_PROMPT,
            primary_region=CONFIG.LLM_PRIMARY_REGION,
            secondary_region=CONFIG.LLM_SECONDARY_REGION,
            verbose=verbose,
        )

        def correlate_single(span: IndividualDiagnosisSpan):
            result = _correlate_diagnosis_with_meat_tamper(
                manager=_mt_manager,
                diagnosis_text=span.diagnosis_text,
                support_paragraphs=support_paragraphs,
            )
            return span, result

        if verbose:
            logger.info(f"  Correlating each span with MEAT/TAMPER support (workers={n_workers})...")

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(correlate_single, sp) for sp in individual_spans]

            for future in as_completed(futures):
                try:
                    span, result = future.result()

                    if correlation_tokens is not None:
                        correlation_tokens["calls"] += 1
                        correlation_tokens["input_tokens"] += result.get("input_tokens", 0)
                        correlation_tokens["output_tokens"] += result.get("output_tokens", 0)
                        correlation_tokens["cached_tokens"] += result.get("cached_tokens", 0)

                    span.has_meat_tamper_support = result["has_support"]
                    span.meat_tamper_criteria_met = result["criteria_met"] if result["criteria_met"] else None
                    span.support_confidence = result["confidence"]

                    overall_reasoning = result.get("reasoning", "")

                    span.meat_tamper_evidence = {}
                    if result.get("evidence_details") and isinstance(result["evidence_details"], dict):
                        for criterion, details in result["evidence_details"].items():
                            if isinstance(details, dict) and details:
                                clinical_reasoning = (
                                    details.get("clinical_reasoning", "")
                                    or details.get("explanation", "")
                                    or overall_reasoning
                                )
                                span.meat_tamper_evidence[criterion] = {
                                    "clinical_reasoning": clinical_reasoning
                                }

                    if result["has_support"] and result["criteria_met"]:
                        for criterion in result["criteria_met"]:
                            if criterion not in span.meat_tamper_evidence or \
                               not span.meat_tamper_evidence[criterion].get("clinical_reasoning"):
                                span.meat_tamper_evidence[criterion] = {
                                    "clinical_reasoning": overall_reasoning or (
                                        f"{criterion} criterion satisfied based on "
                                        "MEAT/TAMPER documentation found in the chart."
                                    )
                                }

                    if not span.meat_tamper_evidence:
                        span.meat_tamper_evidence = None

                    if result["has_support"]:
                        spans_with_support += 1
                        span.no_support_reason = ""
                        for criterion in result["criteria_met"]:
                            criteria_met_counts[criterion] = criteria_met_counts.get(criterion, 0) + 1
                        logger.debug(f"    ✓ {span.diagnosis_text[:60]} (criteria={result['criteria_met']})")
                    else:
                        spans_without_support += 1
                        span.meat_tamper_evidence = None
                        span.no_support_reason = "No MEAT/TAMPER documentation found"
                        logger.debug(f"    ○ {span.diagnosis_text[:60]} | {result['reasoning'][:50]}")

                except Exception as e:
                    logger.error(f"Failed to correlate span: {e}")
                    spans_without_support += 1

        if verbose:
            logger.info(f"  Correlation results (per-span):")
            logger.info(f"    - Spans with MEAT/TAMPER support: {spans_with_support}")
            logger.info(f"    - Spans without support: {spans_without_support}")
            if individual_spans:
                logger.info(
                    f"    - Support rate: {spans_with_support / len(individual_spans) * 100:.1f}%"
                )

        state["stats"]["meat_tamper_correlation"] = {
            "total_diagnoses": len(individual_spans),
            "with_support": spans_with_support,
            "without_support": spans_without_support,
            "support_rate": spans_with_support / len(individual_spans) if individual_spans else 0.0,
            "criteria_counts": criteria_met_counts,
        }

        if correlation_tokens is not None:
            if "token_usage" not in state["stats"]:
                state["stats"]["token_usage"] = {}
            state["stats"]["token_usage"]["meat_tamper_correlation"] = correlation_tokens

        return state

    except Exception as e:
        logger.error(f"MEAT/TAMPER correlation failed: {e}")
        import traceback
        traceback.print_exc()
        state["error"] = str(e)
        return state

    finally:
        if _mt_manager is not None:
            _mt_manager.close()


# =============================================================================
# Node 4 (DX-only mode): Bypass MEAT/TAMPER Correlation
# =============================================================================

def bypass_support_correlation_node(state: PipelineState) -> PipelineState:
    """
    Node 4 (DX-only mode): Pass individual diagnosis spans through without
    MEAT/TAMPER correlation.
    """
    logger = logging.getLogger(__name__)
    verbose = state.get("verbose", False)

    if verbose:
        logger.info("=" * 60)
        logger.info("NODE 4: BYPASS — DX-Only Mode (No MEAT/TAMPER Correlation)")
        logger.info("=" * 60)

    if state.get("error"):
        return state

    individual_spans: List[IndividualDiagnosisSpan] = state.get("individual_diagnosis_spans", [])

    if verbose:
        logger.info(f"  Spans to pass through: {len(individual_spans)}")
        logger.info("  (Skipping MEAT/TAMPER correlation — DX-only mode)")

    for span in individual_spans:
        span.has_meat_tamper_support = False
        span.meat_tamper_criteria_met = None
        span.meat_tamper_evidence = None
        span.support_confidence = 0.0
        span.no_support_reason = "DX-only mode — MEAT/TAMPER correlation disabled"

    state["stats"]["meat_tamper_correlation"] = {
        "total_diagnoses": len(individual_spans),
        "with_support": 0,
        "without_support": len(individual_spans),
        "support_rate": 0.0,
        "criteria_counts": {},
        "mode": "dx_only",
    }

    if verbose:
        logger.info(f"  Passed {len(individual_spans)} spans to hybrid search (DX-only)")

    return state


# =============================================================================
# Span Utility
# =============================================================================

def _word_range_to_span(
    words: list,
    start: int,
    end: int,
    page_width: int,
    page_height: int,
) -> Tuple[str, List[float], List[List[int]]]:
    """
    Build (span_text, coordinates, word_bboxes) from hOCR word objects in [start, end).

    span_text      — exact text reconstructed by joining word.text with spaces
    coordinates    — [page_w, page_h, x0, y0, x1, y1, 0] bounding box of the word range
    word_bboxes    — per-word [[x0,y0,x1,y1], ...] from hOCR data
    """
    n = len(words)
    start = max(0, min(start, n))
    end   = max(start, min(end, n))

    if start >= end:
        return "", [float(page_width), float(page_height), 0.0, 0.0, 0.0, 0.0, 0.0], []

    span_words = words[start:end]
    span_text  = " ".join(w.text for w in span_words)

    xs0 = [w.bbox[0] for w in span_words]
    ys0 = [w.bbox[1] for w in span_words]
    xs1 = [w.bbox[2] for w in span_words]
    ys1 = [w.bbox[3] for w in span_words]

    x0, y0 = float(min(xs0)), float(min(ys0))
    x1, y1 = float(max(xs1)), float(max(ys1))
    coordinates = [float(page_width), float(page_height), x0, y0, x1, y1, 0.0]
    word_bboxes = [list(w.bbox) for w in span_words]

    return span_text, coordinates, word_bboxes
