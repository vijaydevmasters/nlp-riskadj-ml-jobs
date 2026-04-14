"""
LLM-Based Evidence Data Cleaner for NER Training
=================================================

PURPOSE
-------
evidence_data.csv contains EVIDENCE_TXT rows that have noisy OCR text —
the raw text contains the diagnosis but is contaminated by surrounding
chart noise (abbreviations, plan text, irrelevant symbols, etc.).

This script uses Gemini to:
  1. Look at each EVIDENCE_TXT together with its DX_CD / DX_DSC
  2. Optionally load the hOCR page for richer context
  3. Return a CLEAN_EVIDENCE_TXT — the minimal, diagnosis-only span
     that is a near-exact substring of the original OCR text

The cleaned CSV (evidence_data_ner_cleaned.csv) is then used by
ner_dataset_builder.py to generate BIO-tagged training data for
BioClinical-ModernBERT NER fine-tuning.

OUTPUT COLUMNS (same as input + one new column)
------------------------------------------------
  CHRT_IMG_FILE_KEY_ID | CHRT_PAGE_NO | COORDINATE_VAL |
  EVIDENCE_TXT (original) | DX_CD | DX_DSC |
  CLEAN_EVIDENCE_TXT  ← new: LLM-cleaned diagnosis span

USAGE
-----
  # Dry-run on first 50 rows, no GCS access needed:
  python llm_evidence_cleaner.py --max-rows 50 --no-hocr

  # Full run with hOCR context (needs GCS creds):
  python llm_evidence_cleaner.py --output evidence_data_ner_cleaned.csv

  # Resume an interrupted run:
  python llm_evidence_cleaner.py --resume --output evidence_data_ner_cleaned.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import google.auth
from google import genai
from google.genai import types as genai_types
from google.genai.types import GenerateContentConfig, SafetySetting, CreateCachedContentConfig

from config import CONFIG

# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(log_file: Optional[str] = None) -> None:
    handlers: list = [logging.StreamHandler(sys.stdout)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=handlers,
    )
    # Quiet noisy Google libs
    for lib in ("google", "google.auth", "google.api_core",
                "google.cloud", "httpx", "urllib3", "h11", "httpcore"):
        logging.getLogger(lib).setLevel(logging.ERROR)


logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Gemini client helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_gemini_client() -> genai.Client:
    """Initialise Gemini client using Application Default Credentials."""
    credentials, project = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"]
    )
    return genai.Client(
        vertexai=True,
        project=project,
        location="us-central1",
        credentials=credentials,
    )


_SAFETY_SETTINGS = [
    SafetySetting(category="HARM_CATEGORY_HATE_SPEECH",        threshold="OFF"),
    SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT",  threshold="OFF"),
    SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT",  threshold="OFF"),
    SafetySetting(category="HARM_CATEGORY_HARASSMENT",         threshold="OFF"),
]

# ─────────────────────────────────────────────────────────────────────────────
# Data models
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EvidenceRow:
    """One row from evidence_data.csv"""
    row_index: int
    chart_id: str
    page_no: int
    coordinate_val: str
    evidence_txt: str
    dx_cd: str
    dx_dsc: str
    clean_evidence_txt: str = ""      # filled by LLM
    cleaning_status: str = "pending"  # pending | cleaned | skipped | error


@dataclass
class CleaningStats:
    total: int = 0
    cleaned: int = 0
    skipped: int = 0
    errors: int = 0
    already_done: int = 0
    llm_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_tokens: int = 0   # tokens served from explicit cache
    elapsed_seconds: float = 0.0
    cost_usd: float = 0.0

# ─────────────────────────────────────────────────────────────────────────────
# Prompt builder
# ─────────────────────────────────────────────────────────────────────────────

# Padding appended to _SYSTEM_INSTRUCTION when it is below the 1 024-token
# minimum required by Gemini context caching.  It is additional true context
# that helps the model understand the task — not filler.
_CACHE_PADDING = """
ADDITIONAL CONTEXT FOR THE MODEL
==================================
Medical charts contain a mix of diagnostic findings and administrative text.
Diagnostic findings are clinical observations, confirmed diagnoses, symptoms,
lab interpretations, and procedure results that directly support an ICD-10 code.

NOISE CATEGORIES TO STRIP:
  - Section / visit headers:     "Assessment & Plan", "Past Medical History", "CC:"
  - Plan instructions:           "continue", "follow up", "refer to", "order labs"
  - Administrative labels:       "HTN ; HLD ; CVA", "Current Medications"
  - Embedded ICD codes:          "E782", "I10", "I4891" appearing inside the text
  - Quantity / dosage noise:     "16-18 units", "30.60 stenosis", "148.9 6"
  - Visit metadata:              "Date of service", "DOS:", "Chart #", "Patient ID"
  - Provider names / signatures
  - Table separators, bullets, colons used as formatting

DIAGNOSIS SPAN RULES:
  1. Preserve the exact medical terminology from the chart (do not paraphrase).
  2. Include qualifiers that are clinically meaningful:
       "uncontrolled", "type 2", "stage 3", "without heart failure",
       "native coronary artery", "confirmed Past Medical History"
  3. Strip qualifiers that are noise:
       ICD code numbers, dosage amounts, chart-formatting symbols
  4. If the full EVIDENCE_TXT is already the clean diagnosis, return it verbatim.
  5. Minimum span: at least 3 meaningful clinical words.
  6. Maximum span: do not include text from a DIFFERENT diagnosis in the same row.

OUTPUT FORMAT REMINDER:
  Return ONLY a valid JSON array — no markdown code fences, no extra text.
  [{"id": <int>, "clean_evidence_txt": "<string>"}, ...]
"""


_SYSTEM_INSTRUCTION = """You are a clinical NLP expert and medical coder.
Your task is to clean noisy OCR evidence text from medical charts.
You will receive batches of evidence records and must return ONLY the clean
diagnosis text for each one.

RULES:
1. The cleaned text MUST be a near-verbatim substring of the original
   EVIDENCE_TXT (preserve spelling and punctuation from the chart).
2. Remove administrative noise: plan labels, section headers, unrelated
   abbreviations, formatting artifacts, ICD codes embedded in the text, etc.
3. Keep the clinical finding/diagnosis phrase that corresponds to DX_DSC.
4. If EVIDENCE_TXT is already clean (fully matches the diagnosis), keep it.
5. If you cannot identify a clean span, return the first 80 chars of EVIDENCE_TXT.
6. Output ONLY valid JSON — no markdown, no explanation."""


def _build_batch_prompt(rows: List[EvidenceRow], hocr_snippets: Dict[int, str]) -> str:
    """
    Build a single Gemini prompt for a batch of EvidenceRow objects.

    hocr_snippets: optional mapping of row_index → surrounding paragraph text
                   from the hOCR file (used as context when available).
    """
    records = []
    for row in rows:
        rec: Dict = {
            "id": row.row_index,
            "evidence_txt": row.evidence_txt,
            "dx_cd": row.dx_cd,
            "dx_dsc": row.dx_dsc,
        }
        if row.row_index in hocr_snippets:
            rec["hocr_context"] = hocr_snippets[row.row_index]
        records.append(rec)

    records_json = json.dumps(records, ensure_ascii=False, indent=2)

    prompt = f"""Clean the following medical evidence records.

For EACH record extract the minimal diagnosis text from evidence_txt that
matches the clinical meaning of dx_dsc.  Use hocr_context (when provided)
to disambiguate OCR errors.

INPUT RECORDS:
{records_json}

Return a JSON array with exactly {len(rows)} objects, one per input record,
in the SAME ORDER:
[
  {{"id": <id>, "clean_evidence_txt": "<cleaned text>"}},
  ...
]

Respond with ONLY the JSON array."""
    return prompt


# ─────────────────────────────────────────────────────────────────────────────
# hOCR context loader (optional)
# ─────────────────────────────────────────────────────────────────────────────

class HOCRContextProvider:
    """
    Loads hOCR files from GCS and extracts the paragraph(s) around each
    evidence record's coordinate.  Falls back gracefully when unavailable.
    """

    def __init__(self, use_hocr: bool = True):
        self.use_hocr = use_hocr
        self._gcs_loader = None
        self._hocr_parser = None
        self._page_cache: Dict[str, Dict] = {}  # chart_id → {page_no → paragraphs}

        if use_hocr:
            try:
                from gcs_loader import GCSHOCRLoader
                from hocr_parser import HOCRParser
                self._gcs_loader = GCSHOCRLoader(CONFIG.GCS_BUCKET_NAME)
                self._hocr_parser = HOCRParser()
                logger.info("✅ hOCR context provider initialised (GCS)")
            except Exception as exc:
                logger.warning(f"⚠️  Could not init GCS loader — running without hOCR context: {exc}")
                self.use_hocr = False

    def get_snippet(self, row: EvidenceRow, snippet_chars: int = 400) -> Optional[str]:
        """
        Return the hOCR paragraph text that best matches the evidence row.
        Returns None if hOCR is disabled or unavailable.
        """
        if not self.use_hocr:
            return None

        try:
            # Cache per chart
            if row.chart_id not in self._page_cache:
                self._load_chart(row.chart_id)

            page_paragraphs = self._page_cache.get(row.chart_id, {}).get(row.page_no, [])
            if not page_paragraphs:
                return None

            # Find the paragraph whose text best overlaps with evidence_txt
            ev_lower = row.evidence_txt.lower()
            best_para = max(
                page_paragraphs,
                key=lambda p: self._overlap(ev_lower, p.lower()),
                default=None,
            )
            if best_para:
                return best_para[:snippet_chars]
            return None

        except Exception as exc:
            logger.debug(f"hOCR snippet error for {row.chart_id}: {exc}")
            return None

    def _load_chart(self, chart_id: str) -> None:
        """Download + parse one chart's hOCR, populate page cache."""
        self._page_cache[chart_id] = {}
        try:
            hocr_content = self._gcs_loader.get_hocr_content(chart_id)
            if not hocr_content:
                return
            pages = self._hocr_parser.parse_hocr(hocr_content)
            for page_no, page_struct in pages.items():
                self._page_cache[chart_id][page_no] = [
                    p.text for p in page_struct.paragraphs if p.text.strip()
                ]
        except Exception as exc:
            logger.debug(f"Failed to load hOCR for {chart_id}: {exc}")

    @staticmethod
    def _overlap(a: str, b: str) -> float:
        """Simple character-level overlap ratio."""
        if not a or not b:
            return 0.0
        from rapidfuzz import fuzz
        return fuzz.partial_ratio(a[:200], b[:200]) / 100.0


# ─────────────────────────────────────────────────────────────────────────────
# LLM Cleaner
# ─────────────────────────────────────────────────────────────────────────────

class LLMEvidenceCleaner:
    """
    Sends batches of EvidenceRow objects to Gemini and fills in
    clean_evidence_txt for each one.

    Explicit context caching
    ------------------------
    The system instruction is uploaded ONCE via the Gemini Caching API and
    re-used across all batch calls.  This drops the per-call system-instruction
    cost from $0.10/M tokens → $0.01/M tokens (10× cheaper).

    Gemini context caching requirements:
      • Model must support caching (gemini-2.5-flash-lite / gemini-1.5-* / gemini-2.0-*)
      • Minimum 1 024 tokens must be in the cached content
      • The system instruction alone may be below that threshold; the helper
        pads it with the static JSON schema description so it always qualifies.
      • Cache TTL defaults to 10 minutes; bumped to 60 min here so a full run
        of ~500 batches stays within one cache lifetime.
    """

    # Minimum tokens Gemini requires before caching is allowed
    _MIN_CACHE_TOKENS = 1024

    def __init__(
        self,
        model_name: str = CONFIG.VERTEX_GEMINI_MODEL,
        batch_size: int = 20,
        max_retries: int = 3,
        retry_delay: float = 5.0,
        temperature: float = 0.1,
        cache_ttl_seconds: int = 3600,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.temperature = temperature
        self.cache_ttl_seconds = cache_ttl_seconds

        self._client = _get_gemini_client()
        self._cache_name: Optional[str] = None   # set by _create_cache()
        self._gen_config: Optional[GenerateContentConfig] = None

        self._setup_cache_and_config()

        self.stats = CleaningStats()
        logger.info(f"LLMEvidenceCleaner ready — model={model_name}, batch={batch_size}")

    # ------------------------------------------------------------------
    def _setup_cache_and_config(self) -> None:
        """
        Upload the system instruction as an explicit Gemini cached content
        object.  Falls back to inline system_instruction if caching fails
        (e.g. model does not support caching, or token count < 1 024).
        """
        try:
            self._create_cache()
            # When using a cache the system_instruction must NOT be repeated
            # in GenerateContentConfig — the cached content already carries it.
            self._gen_config = GenerateContentConfig(
                cached_content=self._cache_name,
                temperature=self.temperature,
                max_output_tokens=4096,
                safety_settings=_SAFETY_SETTINGS,
            )
            logger.info(f"✅ Explicit context cache created: {self._cache_name}")
            logger.info(
                f"   System instruction cached for {self.cache_ttl_seconds}s "
                f"(~{self.cache_ttl_seconds // 60} min) — "
                f"subsequent calls billed at cached-token rate "
                f"(${CONFIG.COST_PER_1M_CACHED_TOKENS}/M)"
            )
        except Exception as exc:
            logger.warning(
                f"⚠️  Context caching unavailable ({exc}). "
                "Falling back to inline system_instruction (higher cost)."
            )
            self._cache_name = None
            self._gen_config = GenerateContentConfig(
                system_instruction=_SYSTEM_INSTRUCTION,
                temperature=self.temperature,
                max_output_tokens=4096,
                safety_settings=_SAFETY_SETTINGS,
            )

    # ------------------------------------------------------------------
    def _create_cache(self) -> None:
        """
        Upload _SYSTEM_INSTRUCTION to Gemini's CachedContent API.

        The Gemini API requires ≥ 1 024 tokens in the cache.  If the
        system instruction alone is shorter we pad it with the static
        output-schema description (which is always true context).
        """
        # Pad to meet the minimum-token requirement if needed.
        # Each English word ≈ 1.3 tokens; 1 024 tokens ≈ ~780 words.
        padding = ""
        combined = _SYSTEM_INSTRUCTION
        estimated_tokens = len(combined.split()) * 1.3

        if estimated_tokens < self._MIN_CACHE_TOKENS:
            padding = _CACHE_PADDING
            combined = _SYSTEM_INSTRUCTION + "\n\n" + padding

        cached = self._client.caches.create(
            model=self.model_name,
            config=CreateCachedContentConfig(
                system_instruction=combined,
                ttl=f"{self.cache_ttl_seconds}s",
            ),
        )
        self._cache_name = cached.name

    # ------------------------------------------------------------------
    def delete_cache(self) -> None:
        """Explicitly delete the cached content (called at end of pipeline)."""
        if self._cache_name:
            try:
                self._client.caches.delete(name=self._cache_name)
                logger.info(f"🗑️  Deleted context cache: {self._cache_name}")
                self._cache_name = None
            except Exception as exc:
                logger.debug(f"Cache delete failed (non-critical): {exc}")

    # ------------------------------------------------------------------
    def clean_batch(
        self,
        rows: List[EvidenceRow],
        hocr_provider: HOCRContextProvider,
    ) -> List[EvidenceRow]:
        """Clean a list of EvidenceRow objects in one Gemini call."""

        # Build hOCR snippets for rows in this batch
        hocr_snippets: Dict[int, str] = {}
        for row in rows:
            snippet = hocr_provider.get_snippet(row)
            if snippet:
                hocr_snippets[row.row_index] = snippet

        prompt = _build_batch_prompt(rows, hocr_snippets)

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=self._gen_config,
                )
                self.stats.llm_calls += 1

                # Parse usage metadata when available
                if hasattr(response, "usage_metadata") and response.usage_metadata:
                    um = response.usage_metadata
                    self.stats.total_input_tokens += getattr(um, "prompt_token_count", 0)
                    self.stats.total_output_tokens += getattr(um, "candidates_token_count", 0)
                    # cached_content_token_count is populated when explicit
                    # caching is active — track it for accurate cost reporting
                    cached_tokens = getattr(um, "cached_content_token_count", 0)
                    if cached_tokens:
                        self.stats.total_cached_tokens += cached_tokens

                raw_text = response.text.strip()
                cleaned_map = self._parse_llm_response(raw_text, rows)
                return self._apply_cleaned_map(rows, cleaned_map)

            except Exception as exc:
                logger.warning(f"Gemini attempt {attempt}/{self.max_retries} failed: {exc}")
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay * attempt)
                else:
                    logger.error("All retries exhausted — falling back to original text")
                    for row in rows:
                        row.clean_evidence_txt = row.evidence_txt
                        row.cleaning_status = "error"
                    self.stats.errors += len(rows)
                    return rows

        return rows  # unreachable but satisfies type checker

    # ------------------------------------------------------------------
    def _parse_llm_response(
        self, raw: str, rows: List[EvidenceRow]
    ) -> Dict[int, str]:
        """
        Parse Gemini JSON response → {row_index: clean_text}.
        Falls back gracefully for malformed output.
        """
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = "\n".join(
                line for line in raw.splitlines()
                if not line.startswith("```")
            ).strip()

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            # Try to extract JSON array with regex
            import re
            m = re.search(r"\[.*\]", raw, re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(0))
                except Exception:
                    parsed = []
            else:
                parsed = []

        result: Dict[int, str] = {}
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict):
                    rid = item.get("id")
                    txt = item.get("clean_evidence_txt", "").strip()
                    if rid is not None and txt:
                        result[int(rid)] = txt

        # Log any rows that did not receive a cleaned value
        missing = [r.row_index for r in rows if r.row_index not in result]
        if missing:
            logger.debug(f"  ↳ {len(missing)} rows missing from LLM response, using originals")

        return result

    # ------------------------------------------------------------------
    @staticmethod
    def _apply_cleaned_map(
        rows: List[EvidenceRow], cleaned_map: Dict[int, str]
    ) -> List[EvidenceRow]:
        """Write clean_evidence_txt back onto each row."""
        for row in rows:
            cleaned = cleaned_map.get(row.row_index, "").strip()
            if cleaned:
                row.clean_evidence_txt = cleaned
                row.cleaning_status = "cleaned"
            else:
                # Fall back to original
                row.clean_evidence_txt = row.evidence_txt
                row.cleaning_status = "skipped"
        return rows


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint / Resume helpers
# ─────────────────────────────────────────────────────────────────────────────

def _checkpoint_path(output_csv: str) -> str:
    return output_csv.replace(".csv", "_checkpoint.json")


def _load_checkpoint(output_csv: str) -> Dict[int, Dict]:
    """Load previously cleaned rows from a checkpoint file."""
    ckpt = _checkpoint_path(output_csv)
    if not os.path.exists(ckpt):
        return {}
    with open(ckpt, "r", encoding="utf-8") as f:
        data = json.load(f)
    logger.info(f"📂 Loaded checkpoint: {len(data)} rows already cleaned")
    return {int(k): v for k, v in data.items()}


def _save_checkpoint(output_csv: str, done: Dict[int, Dict]) -> None:
    """Persist cleaned rows so far."""
    ckpt = _checkpoint_path(output_csv)
    with open(ckpt, "w", encoding="utf-8") as f:
        json.dump(done, f, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# Pipeline orchestrator
# ─────────────────────────────────────────────────────────────────────────────

class EvidenceCleaningPipeline:
    """
    Full pipeline:
      CSV → EvidenceRow list → batched LLM cleaning → cleaned CSV

    Supports:
      - Resume from checkpoint
      - Optional hOCR context loading
      - Cost estimation
    """

    def __init__(
        self,
        input_csv: str,
        output_csv: str,
        batch_size: int = 20,
        max_rows: Optional[int] = None,
        use_hocr: bool = False,
        resume: bool = False,
        model_name: str = CONFIG.VERTEX_GEMINI_MODEL,
        checkpoint_every: int = 100,
    ):
        self.input_csv = input_csv
        self.output_csv = output_csv
        self.batch_size = batch_size
        self.max_rows = max_rows
        self.use_hocr = use_hocr
        self.resume = resume
        self.model_name = model_name
        self.checkpoint_every = checkpoint_every

    # ------------------------------------------------------------------
    def run(self) -> CleaningStats:
        start = time.time()
        logger.info("=" * 70)
        logger.info("🧹 LLM Evidence Cleaning Pipeline")
        logger.info(f"   Input  : {self.input_csv}")
        logger.info(f"   Output : {self.output_csv}")
        logger.info(f"   Model  : {self.model_name}")
        logger.info(f"   Batch  : {self.batch_size}")
        logger.info(f"   hOCR   : {self.use_hocr}")
        logger.info("=" * 70)

        # 1. Load CSV
        df = self._load_csv()
        if self.max_rows:
            df = df.head(self.max_rows)
            logger.info(f"🔢 Limited to first {self.max_rows} rows (--max-rows)")

        rows = self._df_to_rows(df)

        # 2. Handle resume
        checkpoint: Dict[int, Dict] = {}
        if self.resume:
            checkpoint = _load_checkpoint(self.output_csv)

        pending_rows = [r for r in rows if r.row_index not in checkpoint]
        logger.info(
            f"📊 Total rows: {len(rows):,} | "
            f"Already done: {len(checkpoint):,} | "
            f"Pending: {len(pending_rows):,}"
        )

        # 3. Init services
        hocr_provider = HOCRContextProvider(use_hocr=self.use_hocr)
        cleaner = LLMEvidenceCleaner(
            model_name=self.model_name,
            batch_size=self.batch_size,
        )

        # 4. Process batches
        done: Dict[int, Dict] = dict(checkpoint)
        batches = [
            pending_rows[i : i + self.batch_size]
            for i in range(0, len(pending_rows), self.batch_size)
        ]

        for batch_idx, batch in enumerate(batches, 1):
            logger.info(
                f"  Batch {batch_idx:>4}/{len(batches)} "
                f"(rows {batch[0].row_index}–{batch[-1].row_index})"
            )
            cleaned = cleaner.clean_batch(batch, hocr_provider)

            for row in cleaned:
                done[row.row_index] = {
                    "clean_evidence_txt": row.clean_evidence_txt,
                    "cleaning_status": row.cleaning_status,
                }

            # Checkpoint periodically
            if batch_idx % max(1, self.checkpoint_every // self.batch_size) == 0:
                _save_checkpoint(self.output_csv, done)
                logger.info(f"    💾 Checkpoint saved ({len(done):,} rows)")

        # 5. Build output DataFrame
        df_out = self._merge_results(df, done)
        df_out.to_csv(self.output_csv, index=False)
        logger.info(f"✅ Saved cleaned CSV → {self.output_csv}")

        # 6. Final checkpoint (covers last batch)
        _save_checkpoint(self.output_csv, done)

        # 7. Delete the cached content (free up cache quota)
        cleaner.delete_cache()

        # 8. Stats
        stats = cleaner.stats
        stats.total = len(rows)
        stats.already_done = len(checkpoint)
        stats.cleaned = sum(1 for v in done.values() if v["cleaning_status"] == "cleaned")
        stats.skipped = sum(1 for v in done.values() if v["cleaning_status"] == "skipped")
        stats.errors  = sum(1 for v in done.values() if v["cleaning_status"] == "error")
        stats.elapsed_seconds = time.time() - start
        # Non-cached input tokens = prompt tokens minus the cached portion
        non_cached_input = max(0, stats.total_input_tokens - stats.total_cached_tokens)
        stats.cost_usd = (
            non_cached_input            / 1_000_000 * CONFIG.COST_PER_1M_INPUT_TOKENS +
            stats.total_cached_tokens   / 1_000_000 * CONFIG.COST_PER_1M_CACHED_TOKENS +
            stats.total_output_tokens   / 1_000_000 * CONFIG.COST_PER_1M_OUTPUT_TOKENS
        )

        self._print_stats(stats)
        return stats

    # ------------------------------------------------------------------
    def _load_csv(self) -> pd.DataFrame:
        if not os.path.exists(self.input_csv):
            raise FileNotFoundError(f"Input CSV not found: {self.input_csv}")
        df = pd.read_csv(self.input_csv)
        logger.info(f"✅ Loaded {len(df):,} rows from {self.input_csv}")

        # Validate required columns
        required = ["CHRT_IMG_FILE_KEY_ID", "CHRT_PAGE_NO", "EVIDENCE_TXT", "DX_CD", "DX_DSC"]
        missing_cols = [c for c in required if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing columns in CSV: {missing_cols}")

        # Fill COORDINATE_VAL if absent
        if "COORDINATE_VAL" not in df.columns:
            df["COORDINATE_VAL"] = ""

        return df

    # ------------------------------------------------------------------
    @staticmethod
    def _df_to_rows(df: pd.DataFrame) -> List[EvidenceRow]:
        rows = []
        for idx, row in df.iterrows():
            rows.append(EvidenceRow(
                row_index=int(idx),
                chart_id=str(row["CHRT_IMG_FILE_KEY_ID"]).strip(),
                page_no=int(row["CHRT_PAGE_NO"]) if pd.notna(row["CHRT_PAGE_NO"]) else 1,
                coordinate_val=str(row.get("COORDINATE_VAL", "")).strip(),
                evidence_txt=str(row["EVIDENCE_TXT"]).strip(),
                dx_cd=str(row["DX_CD"]).strip(),
                dx_dsc=str(row["DX_DSC"]).strip(),
            ))
        return rows

    # ------------------------------------------------------------------
    @staticmethod
    def _merge_results(df: pd.DataFrame, done: Dict[int, Dict]) -> pd.DataFrame:
        df_out = df.copy()
        clean_texts = []
        statuses = []
        for idx in df_out.index:
            result = done.get(int(idx), {})
            clean_texts.append(result.get("clean_evidence_txt", str(df_out.loc[idx, "EVIDENCE_TXT"])))
            statuses.append(result.get("cleaning_status", "pending"))
        df_out["CLEAN_EVIDENCE_TXT"] = clean_texts
        df_out["CLEANING_STATUS"] = statuses
        return df_out

    # ------------------------------------------------------------------
    @staticmethod
    def _print_stats(stats: CleaningStats) -> None:
        logger.info("")
        logger.info("─" * 50)
        logger.info("📊 Cleaning Summary")
        logger.info(f"   Total rows       : {stats.total:,}")
        logger.info(f"   Already done     : {stats.already_done:,}")
        logger.info(f"   Cleaned by LLM   : {stats.cleaned:,}")
        logger.info(f"   Skipped (kept)   : {stats.skipped:,}")
        logger.info(f"   Errors           : {stats.errors:,}")
        logger.info(f"   LLM API calls    : {stats.llm_calls:,}")
        logger.info(f"   Input  tokens    : {stats.total_input_tokens:,}")
        logger.info(f"   Cached tokens    : {stats.total_cached_tokens:,}  ← served from cache")
        logger.info(f"   Output tokens    : {stats.total_output_tokens:,}")
        logger.info(f"   Est. cost        : ${stats.cost_usd:.4f}")
        logger.info(f"   Elapsed time     : {stats.elapsed_seconds:.1f}s")
        logger.info("─" * 50)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="LLM-based evidence data cleaner for NER training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        default=CONFIG.EVIDENCE_CSV,
        help="Path to input evidence_data.csv",
    )
    parser.add_argument(
        "--output",
        default="./data/evidence_data_ner_cleaned.csv",
        help="Path for the cleaned output CSV",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="Number of rows per Gemini call (20–50 recommended)",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Limit processing to first N rows (useful for dry-runs)",
    )
    parser.add_argument(
        "--use-hocr",
        action="store_true",
        default=False,
        help="Load hOCR files from GCS to provide additional paragraph context",
    )
    parser.add_argument(
        "--no-hocr",
        dest="use_hocr",
        action="store_false",
        help="Disable hOCR context (default; no GCS access needed)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help="Resume from an existing checkpoint (skip already-cleaned rows)",
    )
    parser.add_argument(
        "--model",
        default=CONFIG.VERTEX_GEMINI_MODEL,
        help="Gemini model name",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=100,
        help="Save checkpoint every N rows processed",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional path to write log file",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_file)

    # Ensure output directory exists
    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)

    pipeline = EvidenceCleaningPipeline(
        input_csv=args.input,
        output_csv=args.output,
        batch_size=args.batch_size,
        max_rows=args.max_rows,
        use_hocr=args.use_hocr,
        resume=args.resume,
        model_name=args.model,
        checkpoint_every=args.checkpoint_every,
    )

    stats = pipeline.run()

    if stats.errors > 0:
        logger.warning(
            f"⚠️  {stats.errors} rows had LLM errors and fell back to original text"
        )
    logger.info("🎉 Done! Next step: run ner_dataset_builder.py to create BIO training data.")


if __name__ == "__main__":
    main()

