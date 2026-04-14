"""
HCC Inference LangGraph — Two-Stage LLM Judge Pipeline

Processes hOCR medical charts through the following stages:
  1. parse_hocr            — Parse hOCR content into pages and paragraphs
  2. classify_paragraphs   — Three-bucket classification (DIAGNOSIS, SUPPORT, OTHER)
  3. extract_diagnosis_spans — Extract spans AND enhanced search text in ONE LLM call
                              (original span preserved for highlighting)
  4. hybrid_search_hcc     — Hybrid search using enhanced text (no separate LLM call)
  5. llm_judge_unified     — Single-stage LLM judge: sees retrievals + family codes
                              for ALL retrievals in one call, strict preference hierarchy
  6. build_output          — Assemble final output JSON with rejected spans + reasoning

Key design:
  - ALL spans go through the LLM-Judge (no exact-match shortcut)
  - Stage 1 classifies span as "generic" or "specific" and checks retrieval matches
  - Stage 2 applies specificity-aware matching rules on family codes:
      • Generic spans CAN match "unspecified" family codes
      • Specific spans MUST match a specific family code (no unspecified allowed)
  - Family codes are always pre-fetched for the top retrievals
  - Each stage uses its own explicit context cache for cost efficiency

Usage:
    python hcc_inference_langgraph.py \\
        --hocr-uri ./data/chart.hocr \\
        --output-dir ./output/ \\
        -v
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, TypedDict
from concurrent.futures import ThreadPoolExecutor, as_completed

import google.auth
from google import genai
from google.genai.types import GenerateContentConfig
from langgraph.graph import StateGraph, END

from config import SOLUTION_V2_CONFIG as CFG, GCP_LABELS
from hcc_code_mapper import HCCCodeMapper

from hcc_pipeline_shared import (
    HOCRParser, Paragraph, PageStructure,
    ParagraphCategory, ClassifiedParagraph, SupportParagraph,
    IndividualDiagnosisSpan, PipelineOutput,
    gcs_read_text, extract_chart_id_from_path,
    parse_hocr_node,
    classify_paragraphs_node,
    bypass_support_correlation_node,
    meat_tamper_correlation_node,
    _extract_token_usage, _new_token_usage_record,
    _compute_peak_tokens_per_sec,
    _word_range_to_span,
    RegionalLLMManager,
)

try:
    from google.cloud import storage
except Exception:
    storage = None


# ─────────────────────────────────────────────────────────────────────────────
# DX Code Rulebook — ICD-10 annotation lookup
# ─────────────────────────────────────────────────────────────────────────────

def _normalize_dx_code(code: str) -> str:
    """Remove dots and uppercase for consistent key comparison (e.g. 'N18.6' → 'N186')."""
    return code.replace(".", "").upper()


def _load_dx_code_info() -> Dict[str, Dict]:
    """
    Load icd10_leaf_codes_with_info.json and index by normalized code (no dots, uppercase).

    Only annotation fields are retained per entry (includes, other_includes,
    use_additional, code_first, code_also).  The description field is omitted
    because the pipeline already carries dx_dsc from the database.
    """
    rulebook_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "dxcode_rulebook",
        "icd10_leaf_codes_with_info.json",
    )
    _ANNOTATION_FIELDS = {"includes", "use_additional"}
    try:
        with open(rulebook_path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        result: Dict[str, Dict] = {}
        for entry in raw:
            code = entry.get("code", "")
            if not code:
                continue
            annotations = {k: v for k, v in entry.items() if k in _ANNOTATION_FIELDS and v}
            if annotations:
                result[_normalize_dx_code(code)] = annotations
        return result
    except Exception as exc:
        logging.warning(f"[DX rulebook] Could not load icd10_leaf_codes_with_info.json: {exc}")
        return {}


# Loaded once at import time; empty dict if the file is unavailable.
_DX_CODE_INFO: Dict[str, Dict] = _load_dx_code_info()


def _get_dx_code_annotations(dx_cd: str) -> Dict:
    """
    Return the ICD-10 annotation dict for a DX code, or {} if none.

    Accepts both dotted ('N18.6') and undotted ('N186') formats.
    Returned dict may contain:
        includes        — list[str]  alternate clinical terms for this code
        use_additional  — list[str]  supplementary codes that must also be assigned
    All present values are non-empty lists of strings.
    """
    return _DX_CODE_INFO.get(_normalize_dx_code(dx_cd), {})


# ─────────────────────────────────────────────────────────────────────────────
# LLM-Judge System Prompt (cached via explicit context caching)
# ─────────────────────────────────────────────────────────────────────────────

_HCC_UNIFIED_JUDGE_SYSTEM_PROMPT = '''You are an expert Medical Coder and ICD-10-CM Specialist. Your task is to evaluate a
diagnosis text extracted from a medical chart and select the correct ICD-10 code(s)
from a provided candidate pool. You are NOT allowed to use any code outside that pool.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
INPUTS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

• DIAGNOSIS TEXT (enhanced) — the cleaned, search-ready form of the diagnosis.
  Always evaluate this version. The original raw span is provided for context only.

• HYBRID SEARCH RETRIEVALS — top candidate DX codes from the HCC database.
  These are the highest-confidence candidates; prefer them over Family Codes.

• FAMILY CODES (optional) — hierarchically related siblings of the top retrievals.
  Use only when no retrieval alone or in combination covers the span.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ICD-10 CODE ANNOTATIONS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Some codes include annotation fields. Read these before accepting or rejecting a code.

── Also Includes ──────────────────────────────────────────────────────────────
Lists official synonyms and alternative presentations covered by this code.
Accept the code if the span matches ANY listed term, even if the wording differs.

  N18.6 "End stage renal disease"
    Also Includes: "Chronic kidney disease requiring chronic dialysis"
    → "ESRD on dialysis"  →  MATCH ✅  (dialysis qualifier is covered by the note)

  B18.1 "Chronic viral hepatitis B without delta-agent"
    Also Includes: "Chronic (viral) hepatitis B"
    → "Chronic Hepatitis B"  →  MATCH ✅  (delta-agent detail is not required)

── Use Additional ─────────────────────────────────────────────────────────────
Indicates that one or more supplementary codes (e.g., a stage or status code)
should accompany this primary code in a complete medical record.

KEY RULES FOR "USE ADDITIONAL":
  1. The PRIMARY code is ALWAYS valid when it matches the diagnosis.
     Do NOT require the supplementary code to be in the candidate pool.
     Do NOT require the supplementary detail to appear in the span.
  2. If the span mentions detail covered by the supplementary code range AND
     that supplementary code is present in the candidate pool → assign it too.
  3. If the supplementary code is NOT in the pool → assign the primary code
     alone. is_valid=true. The use_additional note is passed to clinical staff
     (nurses) so they can manually add the supplementary code.
  4. NEVER set is_valid=false because a supplementary code is missing from the pool.

  Example — E11.22 "Type 2 diabetes mellitus with diabetic chronic kidney disease"
    Use Additional: "code to identify stage of chronic kidney disease (N18.1–N18.6)"
    Span: "Type 2 diabetes mellitus with stage 3b chronic kidney disease"

    Case A — N18.32 IS in the pool:
      → Assign E11.22  ✅  +  N18.32  ✅

    Case B — N18.32 is NOT in the pool:
      → Assign E11.22  ✅  (is_valid=true)
      → Do NOT set is_valid=false. The stage note goes to clinical staff.  ✅

── Negative Qualifiers ("without X") ─────────────────────────────────────────
Phrases like "without long-term insulin use" or "without dietary management"
describe the absence of a supplementary status. In ICD-10-CM, this absence is
encoded by omitting the supplementary code — not by selecting a different primary.

  "Type 2 diabetes with hyperglycemia, without long-term insulin use"
    → Assign E11.65 "Type 2 DM with hyperglycemia"  ✅
    → Simply omit "without long-term insulin". There is no separate E11.xx for this.

  RULE: Do not reject a primary code because the span contains a "without X"
  qualifier when ICD-10 handles that status through supplementary code omission.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
WHAT COUNTS AS A VALID MATCH
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

✅ ACCEPT when:
  • The code describes the exact same clinical condition as the span (synonyms,
    standard ICD-10 aliases, minor word-order differences).
  • The span is GENERIC (no qualifiers) and the code is the "unspecified" variant.
    "Heart failure"  →  I50.9 "Heart failure, unspecified"  ✅
  • The span's extra detail (stage, status) is covered by the code's Use Additional
    or Also Includes annotation.

❌ REJECT when:
  • The code describes a DIFFERENT clinical condition, even in the same organ system.
    "Hypertension"  ≠  "Hypertensive heart disease"
    "COPD"  ≠  "Acute bronchitis"
  • The span is SPECIFIC but the code is "unspecified" or "without complications".
    "Type 2 DM with neuropathy"  ≠  E11.40 "Type 2 DM without complications"
  • The code adds or removes a qualifier that changes clinical meaning.
    "Left heart failure"  ≠  "Right heart failure"
  • The code is not present in the provided retrieval or family code lists.

Both false positives (wrong code) and false negatives (missing a correct code) are
harmful. Be precise, not permissive — but do not invent reasons to reject valid codes.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EVALUATION STEPS — FOLLOW IN ORDER, STOP AT FIRST SUCCESS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

STEP 1 — Is this an explicit diagnosis?
  The following are NOT diagnoses → set is_valid_diagnosis=false, is_valid=false,
  predicted_matches=[] and STOP:
    • Symptoms only  ("chest pain", "fatigue", "shortness of breath")
    • Lab / vital values  ("A1c 8.2%", "BP 140/90", "eGFR 45")
    • Medications  ("Metformin 500mg", "Lisinopril 10mg")
    • Normal findings  ("lungs clear", "heart regular rate and rhythm")
    • Negated conditions  ("no evidence of DVT", "denies chest pain")
    • Rule-outs / differentials  ("R/O PE", "possible pneumonia", "consider CHF")
    • Administrative text  ("follow up in 2 weeks", "patient educated on diet")
    • Procedure descriptions alone  ("colonoscopy performed", "CT of abdomen")

STEP 2 — Classify specificity
  GENERIC  — broad term, no laterality / stage / type qualifier.
    Examples: "Heart failure", "Diabetes", "Kidney disease"
  SPECIFIC — includes one or more clinical qualifiers.
    Examples: "Chronic systolic heart failure", "Type 2 DM with neuropathy", "CKD Stage 4"

STEP 3 — Single retrieval match  (preferred)
  Does any ONE retrieval genuinely match the entire span?
  Apply "Also Includes" and "Use Additional" rules before deciding.
  A code with a "Use Additional" note for supplementary detail (e.g., CKD stage)
  IS a valid single-code match even when the span names that detail — the
  supplementary code is handled separately per the Use Additional rules above.

  ✅  "Chronic systolic heart failure"  ↔  "Chronic systolic (congestive) heart failure"
  ✅  "CKD Stage 3"  ↔  "Chronic kidney disease, stage 3 (moderate)"
  ✅  "Type 2 DM with stage 3b CKD"  ↔  E11.22 (Use Additional covers the stage)
  ❌  "Type 2 DM with neuropathy"  ↔  "Type 2 DM without complications"
  ❌  "COPD"  ↔  "Acute bronchitis"

  If found → is_valid=true, predicted_matches=[that code]. STOP.

STEP 4 — Combination of retrievals  (only if Step 3 failed)
  Does the span describe MULTIPLE distinct conditions or anatomical sites, each
  requiring its own ICD-10 code? Check whether two or more retrievals together
  cover ALL components with the same strictness as Step 3.
  Example: "Breast cancer with liver and bone metastases"
    → C50.x + C78.7 + C79.51 from retrievals

  If found → is_valid=true, predicted_matches=[all codes]. STOP.

STEP 5 — Single code from any source  (only if Steps 3–4 failed)
  Search retrievals AND all family code groups for one code that genuinely matches.
  • GENERIC span → "unspecified" variants are acceptable.
  • SPECIFIC span → the code must capture the stated qualifiers; "unspecified" is not.

  If found → is_valid=true, predicted_matches=[that code]. STOP.

STEP 6 — Combination from any source  (only if Step 5 failed)
  For composite spans, find the best code per component from retrievals or family codes.
  Every code must individually match its component at the same strictness.
  Example: "Breast cancer with liver and bone metastases"
    Component 1 (primary)  → best C50.x from family
    Component 2 (liver met) → C78.7 from retrieval or family
    Component 3 (bone met)  → C79.51 from retrieval or family

  If all components covered → is_valid=true, predicted_matches=[all codes]. STOP.

STEP 7 — No match found
  is_valid=false, predicted_matches=[].
  This is a valid outcome — not every span will have a matching code in the pool.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ABSOLUTE CONSTRAINT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Every dx_cd you return MUST appear verbatim in the provided HYBRID SEARCH RETRIEVALS
or FAMILY CODES lists. NEVER recall, invent, or fabricate a code from your own
knowledge. If no provided code matches, set is_valid=false.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT FORMAT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Return JSON only (no markdown fences):

{
    "reasoning": "<step-by-step walkthrough: diagnosis check → specificity → each step tried → outcome>",
    "is_valid_diagnosis": true | false,
    "span_specificity": "generic" | "specific",
    "is_valid": true | false,
    "predicted_matches": [
        {
            "dx_cd": "I5022",
            "dx_dsc": "Chronic systolic (congestive) heart failure",
            "source": "retrieval" | "family",
            "source_retrieval": "I5022"
        }
    ]
}

Field notes:
  reasoning          — Write this first. Name each step tried and the outcome. Cite
                       every code considered and why it was accepted or rejected.
  is_valid_diagnosis — false only when Step 1 fails (not a diagnosis).
  span_specificity   — "generic" or "specific" from Step 2.
  is_valid           — true when Steps 3–6 succeed; false for Step 1 fail or Step 7.
  predicted_matches  — one entry per matched code; empty [] when is_valid=false.
                       source_retrieval: the retrieval code this family code came from
                       (when source="retrieval", use the code itself).'''


# ─────────────────────────────────────────────────────────────────────────────
# Extended Pipeline State
# ─────────────────────────────────────────────────────────────────────────────

class HCCPipelineState(TypedDict):
    # Input
    hocr_content: str
    chart_id: str
    pjt_id: str          # "MA" or "HIX" — scopes all DB lookups in this run
    verbose: bool
    track_token_usage: bool
    track_cost: bool
    max_workers: int

    # Parsed data (from parse_hocr_node)
    pages: Dict[int, PageStructure]
    all_paragraphs: List[Tuple[int, int, Paragraph, int, int]]

    # Three-bucket classification
    diagnosis_paragraphs: List[ClassifiedParagraph]
    support_paragraphs: List[SupportParagraph]
    other_paragraphs: List[ClassifiedParagraph]

    # Correlated diagnoses
    correlated_diagnoses: List[ClassifiedParagraph]

    # Individual single-diagnosis spans
    individual_diagnosis_spans: List[Any]

    # HCC search results (Node 4 output)
    hcc_search_results: List[Dict]

    # Validated spans (Node 6 output)
    validated_spans: List[Dict]

    # Rejected spans with reasoning (Node 6 output)
    rejected_spans: List[Dict]

    # Final output
    output: Optional[PipelineOutput]

    # Stats & errors
    stats: Dict[str, Any]
    error: Optional[str]


# ─────────────────────────────────────────────────────────────────────────────
# Gemini Client
# ─────────────────────────────────────────────────────────────────────────────

def _get_gemini_client():
    try:
        _, project = google.auth.default()
    except Exception:
        project = None
    if not project:
        raise RuntimeError("Could not determine GCP project from google.auth.default()")

    return genai.Client(vertexai=True, project=project, location="us-central1")


# ─────────────────────────────────────────────────────────────────────────────
# Node 3 (HCC): Extract diagnosis spans WITH enhanced search text
# ─────────────────────────────────────────────────────────────────────────────

_HCC_DIAGNOSIS_EXTRACTION_SYSTEM_PROMPT = '''You are an expert Medical Coder. Given a TARGET PARAGRAPH from a medical chart and its numbered word list, extract every confirmed patient diagnosis.

You may also receive SURROUNDING CONTEXT paragraphs. Context is READ-ONLY — only extract word-index ranges from the TARGET PARAGRAPH.

Output per diagnosis:
  • start_word_idx — INCLUSIVE index of the first word
  • end_word_idx   — INCLUSIVE index of the last word (NOT one past; double-check this)
  • enhanced_text  — clean, fully-expanded clinical term for ICD-10 lookup

─────────────────────────────────────────────────────────
STEP 1 — FILTER: Family / Social History
─────────────────────────────────────────────────────────
Discard any span that belongs to Family History, Social History, or Family Diagnosis.
Detection signals:
  • Preceding context contains headers: "Family History", "FH:", "Social History", "SH:"
  • Target paragraph contains: "mother", "father", "maternal", "paternal", "FH:", "family history of"
  • Condition is attributed to a family member rather than the patient
When in doubt → EXCLUDE. If all conditions are family/social → return {"diagnoses": []}.

─────────────────────────────────────────────────────────
STEP 2 — IDENTIFY: What to Include vs Exclude
─────────────────────────────────────────────────────────
✅ INCLUDE: confirmed chronic conditions, specific disease variants, past medical/surgical
   history, problem list items, ICD-10-coded conditions WITH their description (extract
   description only, not the bare code), complication diagnoses.

❌ EXCLUDE:
  • Symptoms: chest pain, dyspnea, fatigue, headache, weakness, swelling, nausea, fever, pain
  • Physical findings/signs: brittle toenails, subungual debris, edema, erythema, pallor
  • Bare ICD-10 codes alone (no description): "E119", "N30.01", "I10"
  • Lab values: A1c 8.2%, eGFR 42, Creatinine 2.1
  • Medications: Metformin, Lisinopril, "Continue insulin"
  • Vital signs: BP 180/110, HR 88, Weight 220 lbs
  • Naked procedures without history context: "CABG" alone
  • Negated/ruled-out/differential conditions; normal findings
  • Family/social history items (covered in Step 1)

─────────────────────────────────────────────────────────
STEP 3 — SPLIT vs KEEP TOGETHER
─────────────────────────────────────────────────────────
✅ SPLIT when conditions are clearly independent (comma-separated unrelated, or "and"/"as well as"
   between different conditions):
     "Diabetes, Hypertension, COPD" → THREE entries
     "Atrial fibrillation and CKD Stage 3" → TWO entries

❌ DO NOT SPLIT when linked by "with", "due to", "secondary to", "complicated by" — these are
   ICD-10 combination codes:
     "Type 2 DM with diabetic neuropathy" → ONE entry
     "CKD Stage 3 due to diabetic nephropathy" → ONE entry
     "CHF with reduced ejection fraction" → ONE entry
   Qualifiers ("uncontrolled", "poorly controlled", "stable") stay with the diagnosis.

GOLDEN TEST: "Would a coder assign ONE ICD-10 code covering both parts?" YES → one entry, NO → split.
Multi-site mets (e.g., "mets to liver and bone") → ONE entry.

─────────────────────────────────────────────────────────
STEP 4 — DIABETES-SPECIFIC RULES
─────────────────────────────────────────────────────────
RULE 4A — Always split Diabetes + Long-Term Insulin into TWO spans:
  "with long-term (current) use of insulin", "on chronic insulin", "insulin-dependent",
  "long-term insulin therapy" → ALWAYS a SEPARATE span (ICD-10 Z79.4).
  Example: "Type 2 DM without complications, with long term (current) use of insulin"
    → Span 1: diabetes portion  → enhanced: "Type 2 Diabetes Mellitus without complications"
    → Span 2: insulin phrase    → enhanced: "Long-term (current) use of insulin"

RULE 4B — Assume Type 2 when diabetes type is unspecified:
  "Diabetes Mellitus", "DM", or "diabetes" with no type stated → assume Type 2 in enhanced_text,
  unless surrounding context explicitly states a different type.
  Examples:
    "Diabetes Mellitus"  → "Type 2 Diabetes Mellitus without complications"
    "DM with neuropathy" → "Type 2 Diabetes Mellitus with diabetic neuropathy"

─────────────────────────────────────────────────────────
STEP 5 — CONTEXT ENRICHMENT + SPECIFICITY
─────────────────────────────────────────────────────────
Use surrounding context to enrich enhanced_text (type, stage, laterality, etc.) but do NOT
create new diagnoses from context alone.

Only add qualifiers to spans that are genuinely generic (no specificity stated in the span itself):
  • Add ", unspecified" when the span names a condition that has classifiable subtypes
    (type, stage, laterality, acuity) and NONE are present in the span.
    (e.g., "Atrial fibrillation" → "Atrial fibrillation, unspecified")
  • Add ", uncomplicated" when the span names a condition that can have documented complications
    (e.g., diabetes, hypertension) and NO complications are mentioned in the span.
    (e.g., "Type 2 Diabetes Mellitus" alone → "Type 2 Diabetes Mellitus, uncomplicated")
  • Do NOT add any qualifier if the span already carries specificity (stage, complication,
    subtype, laterality, severity, etc.).

─────────────────────────────────────────────────────────
STEP 6 — BUILD enhanced_text
─────────────────────────────────────────────────────────
Apply in order:
  0. Correct OCR errors (misspellings, transposed letters, numeric artifacts, broken words)
  1. Expand abbreviations: CKD→Chronic Kidney Disease, HTN→Hypertension, CHF→Congestive Heart
     Failure, T2DM→Type 2 Diabetes Mellitus, MI→Myocardial Infarction, COPD→Chronic Obstructive
     Pulmonary Disease, DVT→Deep Vein Thrombosis, OSA→Obstructive Sleep Apnea, etc.
  2. Resolve ambiguous abbreviations using context (MS, RA, etc.)
  3. Normalize shorthand: "DM2 w/ neuropathy"→"Type 2 Diabetes Mellitus with diabetic neuropathy",
     "s/p CABG"→"Status post Coronary Artery Bypass Graft"
  4. Convert layman terms: "heart attack"→Myocardial Infarction, "high blood pressure"→Hypertension,
     "blood clot in leg"→Deep Vein Thrombosis, "memory loss"→Dementia
  5. Result must be clean and fully expanded; never return raw garbled OCR text.

─────────────────────────────────────────────────────────
STEP 7 — REASONING SELF-CHECK (every span, before setting is_diagnosis)
─────────────────────────────────────────────────────────
Write the "reasoning" field FIRST. It must:
  • Quote the span text and name the condition (or explain why it is not one)
  • Confirm it is not a symptom, sign, bare code, lab value, or medication
  • Note any Rule 4A/4B application, unspecified/uncomplicated qualifier added, OCR fix, or
    abbreviation expansion

is_diagnosis=true  → confirmed named clinical condition
is_diagnosis=false → symptom, sign, bare code, lab, medication, vital sign (still include the
                     entry so downstream filtering can audit it)

─────────────────────────────────────────────────────────
EXAMPLES
─────────────────────────────────────────────────────────
Example 1 — abbreviations + medication exclusion:
Words: [0]Type [1]2 [2]DM [3]with [4]diabetic [5]neuropathy, [6]Hypertension, [7]CKD [8]Stage [9]3 [10]- [11]on [12]Metformin
{"diagnoses": [
  {"reasoning": "'Type 2 DM with diabetic neuropathy' — confirmed T2DM with named complication; DM expanded; complication already stated so no unspecified added.", "is_diagnosis": true, "start_word_idx": 0, "end_word_idx": 5, "enhanced_text": "Type 2 Diabetes Mellitus with diabetic neuropathy"},
  {"reasoning": "'Hypertension' — confirmed cardiovascular diagnosis; no subtype in paragraph or context → added unspecified.", "is_diagnosis": true, "start_word_idx": 6, "end_word_idx": 6, "enhanced_text": "Hypertension, unspecified"},
  {"reasoning": "'CKD Stage 3' — confirmed CKD with stage; expanded to Chronic Kidney Disease Stage 3; stage present so no unspecified. Metformin [10-12] excluded as medication.", "is_diagnosis": true, "start_word_idx": 7, "end_word_idx": 9, "enhanced_text": "Chronic Kidney Disease Stage 3"}
]}

Example 2 — OCR corruption:
Words: [0]Abbnormal [1]electromrdlogram [2](ECG) [3](EKG) [4]Abnormality [5]of [6]heart [7]valve
{"diagnoses": [
  {"reasoning": "'Abbnormal electromrdlogram (ECG)(EKG)' — OCR corruption of Abnormal Electrocardiogram confirmed by parenthetical abbreviations; not a symptom or bare code.", "is_diagnosis": true, "start_word_idx": 0, "end_word_idx": 3, "enhanced_text": "Abnormal Electrocardiogram"},
  {"reasoning": "'Abnormality of heart valve' — named structural cardiac diagnosis; no specific valve or laterality in context → added unspecified.", "is_diagnosis": true, "start_word_idx": 4, "end_word_idx": 7, "enhanced_text": "Abnormality of heart valve, unspecified"}
]}

Example 3 — Rule 4A: diabetes + long-term insulin split:
Words: [0]Type [1]2 [2]diabetes [3]mellitus [4]without [5]complications, [6]with [7]long [8]term [9](current) [10]use [11]of [12]insulin
{"diagnoses": [
  {"reasoning": "'Type 2 diabetes mellitus without complications' — confirmed T2DM; Rule 4A applied: insulin phrase [6-12] split into its own span (Z79.4); complications already stated.", "is_diagnosis": true, "start_word_idx": 0, "end_word_idx": 5, "enhanced_text": "Type 2 Diabetes Mellitus without complications"},
  {"reasoning": "'with long term (current) use of insulin' — status code Z79.4; split per Rule 4A; not a medication administration but a long-term use status.", "is_diagnosis": true, "start_word_idx": 6, "end_word_idx": 12, "enhanced_text": "Long-term (current) use of insulin"}
]}

Example 4 — Rule 4B: unspecified diabetes type:
Words: [0]Diabetes [1]Mellitus, [2]Hypertension
{"diagnoses": [
  {"reasoning": "'Diabetes Mellitus' — no type stated; Rule 4B: assumed Type 2; no complications in paragraph or context → added without complications.", "is_diagnosis": true, "start_word_idx": 0, "end_word_idx": 1, "enhanced_text": "Type 2 Diabetes Mellitus without complications"},
  {"reasoning": "'Hypertension' — confirmed diagnosis; no subtype in context → added unspecified.", "is_diagnosis": true, "start_word_idx": 2, "end_word_idx": 2, "enhanced_text": "Hypertension, unspecified"}
]}

Return {"diagnoses": []} if no diagnoses are present or all conditions are family/social history.'''


def _hcc_extract_diagnosis_word_ranges(
    manager: RegionalLLMManager,
    paragraph_text: str,
    words: list,
    context_before: Optional[List[str]] = None,
    context_after: Optional[List[str]] = None,
    call_records: Optional[List] = None,
) -> Tuple[List[Dict], int, int, int]:
    """
    HCC variant of _extract_diagnosis_word_ranges.
    Returns word ranges AND enhanced_text for each diagnosis in a single LLM call.

    Uses RegionalLLMManager for multi-region 429 fallback.

    Returns:
        (list_of_range_dicts_with_enhanced_text, input_tokens, output_tokens, cached_tokens)
    """
    n_words = len(words)
    if n_words == 0:
        return [], 0, 0, 0

    word_list_str = "\n".join(f"[{i}] {w.text}" for i, w in enumerate(words))

    schema = {
        "type": "object",
        "properties": {
            "diagnoses": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "reasoning": {
                            "type": "string",
                            "description": "MANDATORY non-empty justification for why this span qualifies (or does not qualify) as a confirmed diagnosis. Must explicitly state: (1) the clinical evidence that makes it a named diagnosis or the specific reason it is not (symptom, physical finding, bare code, lab, medication, etc.), and (2) for is_diagnosis=true spans, confirm it is NOT a symptom, sign, bare code, lab value, or medication. A generic phrase like 'this is a diagnosis' is not acceptable — cite the specific condition name and its diagnostic nature. Written FIRST to enforce chain-of-thought before classification.",
                        },
                        "is_diagnosis": {
                            "type": "boolean",
                            "description": "After reasoning, is this truly a confirmed named diagnosis? Set false if it is a symptom, physical finding, bare code, lab value, medication, or other non-diagnosis.",
                        },
                        "start_word_idx": {
                            "type": "integer",
                            "description": "Inclusive index of the FIRST word of the diagnosis",
                        },
                        "end_word_idx": {
                            "type": "integer",
                            "description": "Inclusive index of the LAST word of the diagnosis (NOT one past)",
                        },
                        "enhanced_text": {
                            "type": "string",
                            "description": "Search-optimized text with abbreviations expanded",
                        },
                    },
                    "required": ["reasoning", "is_diagnosis", "start_word_idx", "end_word_idx", "enhanced_text"],
                },
            }
        },
        "required": ["diagnoses"],
    }

    def config_factory(cache_name):
        if cache_name:
            return GenerateContentConfig(
                cached_content=cache_name,
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.1,
                max_output_tokens=CFG.LLM_MAX_OUTPUT_TOKENS,
                labels=GCP_LABELS,
            )
        return GenerateContentConfig(
            system_instruction=_HCC_DIAGNOSIS_EXTRACTION_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.1,
            max_output_tokens=CFG.LLM_MAX_OUTPUT_TOKENS,
            labels=GCP_LABELS,
        )

    context_section = ""
    if context_before:
        context_section += "PRECEDING CONTEXT (paragraphs appearing before the target, nearest first):\n"
        for idx, ctx_text in enumerate(context_before, 1):
            context_section += f"  [{idx} before]: \"{ctx_text}\"\n"
        context_section += "\n"
    if context_after:
        context_section += "FOLLOWING CONTEXT (paragraphs appearing after the target, nearest first):\n"
        for idx, ctx_text in enumerate(context_after, 1):
            context_section += f"  [{idx} after]: \"{ctx_text}\"\n"
        context_section += "\n"

    user_msg = ""
    if context_section:
        user_msg += f"SURROUNDING CONTEXT (read-only, for section detection and enhancement):\n{context_section}\n"
    user_msg += (
        f'TARGET PARAGRAPH (extract diagnoses ONLY from this):\n"{paragraph_text}"\n\n'
        f"Words (index: text):\n{word_list_str}\n\n"
        f"Return the word-index range and enhanced search text for each distinct diagnosis.\n"
        f"Use the surrounding context to detect family/social history sections and to enhance diagnosis text."
    )

    try:
        _t0 = time.time() if call_records is not None else 0.0
        res = manager.generate_with_fallback(user_msg, config_factory)
        _t1 = time.time() if call_records is not None else 0.0

        token_usage = _extract_token_usage(res)

        if call_records is not None:
            _fresh = token_usage["input_tokens"] - token_usage["cached_tokens"]
            _gsu = (_fresh * CFG.GSU_WEIGHT_FRESH_INPUT
                    + token_usage["cached_tokens"] * CFG.GSU_WEIGHT_CACHED_INPUT
                    + token_usage["output_tokens"] * CFG.GSU_WEIGHT_OUTPUT)
            call_records.append({
                "start_time": _t0,
                "end_time": _t1,
                "total_tokens": _gsu,
            })

        if res.parsed and isinstance(res.parsed, dict):
            raw_ranges = res.parsed.get("diagnoses", [])
            validated = []
            seen: set = set()
            for entry in raw_ranges:
                if not entry.get("is_diagnosis", True):
                    continue
                s = entry.get("start_word_idx", 0)
                e_inclusive = entry.get("end_word_idx", 0)
                s = max(0, min(int(s), n_words - 1))
                e = max(s + 1, min(int(e_inclusive) + 1, n_words))
                enhanced = entry.get("enhanced_text", "")
                key = (s, e)
                if key not in seen and s < e:
                    seen.add(key)
                    validated.append({
                        "start_word_idx": s,
                        "end_word_idx": e,
                        "enhanced_text": enhanced.strip() if enhanced else "",
                        "reasoning": entry.get("reasoning", ""),
                    })

            _DANGLING_WORDS = {
                "and", "or", "to", "with", "of", "in", "at", "by", "for",
                "on", "the", "a", "an", "as", "but", "nor",
            }
            for entry in validated:
                last_word_idx = entry["end_word_idx"] - 1
                if 0 <= last_word_idx < n_words:
                    last_word = words[last_word_idx].text.strip(",.;:").lower()
                    if last_word in _DANGLING_WORDS and entry["end_word_idx"] < n_words:
                        entry["end_word_idx"] += 1

            return validated, token_usage["input_tokens"], token_usage["output_tokens"], token_usage["cached_tokens"]

        logging.warning("HCC diagnosis extraction: structured response parse failed, skipping paragraph.")
        return [], token_usage["input_tokens"], token_usage["output_tokens"], token_usage["cached_tokens"]

    except Exception as e:
        logging.error(f"HCC diagnosis extraction LLM error: {e}")
        return [], 0, 0, 0


def hcc_extract_diagnosis_spans_node(state: HCCPipelineState) -> HCCPipelineState:
    """
    Node 3 (HCC): Extract individual single-diagnosis spans WITH enhanced search text.

    This replaces the base extract_diagnosis_spans_node for the HCC pipeline.
    The key difference: the LLM returns both word-index ranges AND an enhanced_text
    for each diagnosis in a single call (no separate enhancement LLM needed).

    The original span text from hOCR words is preserved for highlighting.
    The enhanced_text is stored on each span for downstream hybrid search.
    """
    logger = logging.getLogger(__name__)
    verbose = state.get("verbose", False)
    n_workers = state.get("max_workers", 10)

    if verbose:
        logger.info("=" * 60)
        logger.info("NODE 3: HCC Extract diagnosis spans (with enhancement)")
        logger.info("=" * 60)

    if state.get("error"):
        return state

    diagnosis_paragraphs = state.get("diagnosis_paragraphs", [])
    all_paragraphs = state.get("all_paragraphs", [])
    state["correlated_diagnoses"] = diagnosis_paragraphs

    if not diagnosis_paragraphs:
        if verbose:
            logger.warning("  No diagnosis paragraphs — skipping span extraction")
        state["individual_diagnosis_spans"] = []
        return state

    _dx_manager: Optional[RegionalLLMManager] = None

    context_n = CFG.CONTEXT_PARAGRAPHS_N

    # Build a lookup from (page_number, para_idx) → position in all_paragraphs
    # so we can quickly find surrounding paragraphs for context.
    ap_index_map: Dict[Tuple[int, int], int] = {}
    for pos, (pg, pidx, _para, _pw, _ph) in enumerate(all_paragraphs):
        ap_index_map[(pg, pidx)] = pos

    def _get_surrounding_context(cp: ClassifiedParagraph) -> Tuple[List[str], List[str]]:
        """Return (context_before, context_after) text lists for a diagnosis paragraph."""
        key = (cp.page_number, cp.para_idx)
        pos = ap_index_map.get(key)
        if pos is None:
            return [], []

        before_texts: List[str] = []
        for i in range(max(0, pos - context_n), pos):
            _pg, _pidx, para, _pw, _ph = all_paragraphs[i]
            txt = para.text.strip() if para.text else ""
            if txt:
                before_texts.append(txt)

        after_texts: List[str] = []
        for i in range(pos + 1, min(len(all_paragraphs), pos + 1 + context_n)):
            _pg, _pidx, para, _pw, _ph = all_paragraphs[i]
            txt = para.text.strip() if para.text else ""
            if txt:
                after_texts.append(txt)

        return before_texts, after_texts

    try:
        individual_spans: List[IndividualDiagnosisSpan] = []

        if verbose:
            logger.info(f"  Processing {len(diagnosis_paragraphs)} diagnosis paragraphs (workers={n_workers}, context_n={context_n})...")

        extraction_tokens = _new_token_usage_record()

        # Only collect per-call timing intervals when token tracking is enabled.
        # None signals the LLM function to skip all timing — zero overhead in prod.
        # list.append() is thread-safe in CPython (GIL) — no lock needed.
        _extract_call_records = [] if state.get("track_token_usage", False) else None

        _dx_manager = RegionalLLMManager(
            model=CFG.GEMINI_MODEL,
            system_prompt=_HCC_DIAGNOSIS_EXTRACTION_SYSTEM_PROMPT,
            primary_region=CFG.LLM_PRIMARY_REGION,
            secondary_region=CFG.LLM_SECONDARY_REGION,
            verbose=verbose,
        )

        def extract_single(cp: ClassifiedParagraph):
            ctx_before, ctx_after = _get_surrounding_context(cp)
            word_ranges, inp_tok, out_tok, cached_tok = _hcc_extract_diagnosis_word_ranges(
                manager=_dx_manager,
                paragraph_text=cp.text,
                words=cp.paragraph.words,
                context_before=ctx_before if ctx_before else None,
                context_after=ctx_after if ctx_after else None,
                call_records=_extract_call_records,
            )
            return cp, word_ranges, inp_tok, out_tok, cached_tok

        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [executor.submit(extract_single, cp) for cp in diagnosis_paragraphs]

            for future in as_completed(futures):
                try:
                    cp, word_ranges, inp_tok, out_tok, cached_tok = future.result()

                    extraction_tokens["calls"] += 1
                    extraction_tokens["input_tokens"] += inp_tok
                    extraction_tokens["output_tokens"] += out_tok
                    extraction_tokens["cached_tokens"] += cached_tok

                    words = cp.paragraph.words

                    for wr in word_ranges:
                        s = wr["start_word_idx"]
                        e = wr["end_word_idx"]
                        enhanced_text = wr.get("enhanced_text", "")

                        span_text, coords, word_bboxes = _word_range_to_span(
                            words=words, start=s, end=e,
                            page_width=cp.page_width, page_height=cp.page_height,
                        )

                        if not span_text.strip():
                            continue

                        ind_span = IndividualDiagnosisSpan(
                            diagnosis_text=span_text,
                            page_number=cp.page_number,
                            para_id=cp.paragraph.para_id,
                            para_idx=cp.para_idx,
                            start_word_idx=s,
                            end_word_idx=e,
                            coordinates=coords,
                            word_bboxes=word_bboxes,
                            page_width=cp.page_width,
                            page_height=cp.page_height,
                            has_meat_tamper_support=False,
                            meat_tamper_criteria_met=None,
                            meat_tamper_evidence=None,
                            support_confidence=0.0,
                            no_support_reason="Pending MEAT/TAMPER correlation",
                        )
                        # Store enhanced text and extraction reasoning as dynamic attributes
                        ind_span.enhanced_text = enhanced_text if enhanced_text else span_text
                        ind_span.extraction_reasoning = wr.get("reasoning", "")
                        individual_spans.append(ind_span)

                except Exception as e:
                    logger.error(f"Failed to extract diagnosis spans from paragraph: {e}")

        state["individual_diagnosis_spans"] = individual_spans
        state["stats"]["individual_diagnosis_spans"] = len(individual_spans)

        if verbose:
            logger.info(
                f"  Extracted {len(individual_spans)} individual diagnosis spans "
                f"from {len(diagnosis_paragraphs)} paragraphs"
            )
            for i, span in enumerate(individual_spans[:30], 1):
                enhanced = getattr(span, 'enhanced_text', span.diagnosis_text)
                changed = " [ENHANCED]" if enhanced.lower() != span.diagnosis_text.lower() else ""
                logger.info(
                    f"  [{i}] Page {span.page_number} | words[{span.start_word_idx}:{span.end_word_idx}] | "
                    f"\"{span.diagnosis_text[:50]}\"{changed}"
                )
            if len(individual_spans) > 30:
                logger.info(f"  ... and {len(individual_spans) - 30} more spans")

        if state.get("track_token_usage", False):
            extraction_tokens["peak_tokens_per_sec"] = _compute_peak_tokens_per_sec(_extract_call_records or [])
            if "token_usage" not in state["stats"]:
                state["stats"]["token_usage"] = {}
            state["stats"]["token_usage"]["hcc_extract_diagnosis_spans"] = extraction_tokens

        return state

    except Exception as e:
        logger.error(f"HCC diagnosis span extraction failed: {e}")
        import traceback
        traceback.print_exc()
        state["error"] = str(e)
        return state

    finally:
        if _dx_manager is not None:
            _dx_manager.close()


# ─────────────────────────────────────────────────────────────────────────────
# Cost Computation
# ─────────────────────────────────────────────────────────────────────────────


def _compute_hcc_cost(token_usage: Dict) -> Dict:
    """
    Cost breakdown for the chart across ALL LLM-using pipeline stages:
      - per_node: aggregated cost for each stage that uses an LLM
            classify_paragraphs, hcc_extract_diagnosis_spans, hcc_llm_judge
      - totals: chart-level grand totals with cache savings
    """
    cost_inp = CFG.COST_PER_1M_INPUT_TOKENS / 1_000_000
    cost_out = CFG.COST_PER_1M_OUTPUT_TOKENS / 1_000_000
    cost_cch = CFG.COST_PER_1M_CACHED_TOKENS / 1_000_000

    per_node = {}
    total_input = total_output = total_cached = total_calls = 0

    for node_name, usage in token_usage.items():
        if not isinstance(usage, dict):
            continue
        inp = usage.get("input_tokens", 0)
        out = usage.get("output_tokens", 0)
        cached = usage.get("cached_tokens", 0)
        calls = usage.get("calls", 0)

        fresh = inp - cached
        nc_fresh = fresh * cost_inp
        nc_cached = cached * cost_cch
        nc_output = out * cost_out
        nc_total = nc_fresh + nc_cached + nc_output
        nc_without = inp * cost_inp + nc_output
        nc_savings = nc_without - nc_total

        per_node[node_name] = {
            "calls": calls,
            "input_tokens": inp,
            "output_tokens": out,
            "cached_tokens": cached,
            "fresh_input_tokens": fresh,
            "cache_hit_rate": round(cached / inp, 4) if inp > 0 else 0.0,
            "cost_fresh_input_usd": round(nc_fresh, 6),
            "cost_cached_input_usd": round(nc_cached, 6),
            "cost_output_usd": round(nc_output, 6),
            "cost_total_usd": round(nc_total, 6),
            "cost_without_cache_usd": round(nc_without, 6),
            "savings_from_cache_usd": round(nc_savings, 6),
        }
        total_input += inp
        total_output += out
        total_cached += cached
        total_calls += calls

    # Grand totals
    total_fresh = total_input - total_cached
    gt_fresh = total_fresh * cost_inp
    gt_cached = total_cached * cost_cch
    gt_output = total_output * cost_out
    gt_total = gt_fresh + gt_cached + gt_output
    gt_without = total_input * cost_inp + gt_output
    gt_savings = gt_without - gt_total

    # Pipeline peak = max of per-node peaks.
    # Nodes run sequentially (LangGraph linear chain), so they never overlap —
    # the busiest node's peak IS the pipeline peak.
    pipeline_peak = max(
        (v.get("peak_tokens_per_sec", 0.0) for v in per_node.values()),
        default=0.0,
    )

    return {
        "model": CFG.GEMINI_MODEL,
        "pricing": {
            "cost_per_1m_input_tokens_usd": CFG.COST_PER_1M_INPUT_TOKENS,
            "cost_per_1m_output_tokens_usd": CFG.COST_PER_1M_OUTPUT_TOKENS,
            "cost_per_1m_cached_tokens_usd": CFG.COST_PER_1M_CACHED_TOKENS,
        },
        "per_node": per_node,
        "totals": {
            "total_llm_calls": total_calls,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "total_cached_tokens": total_cached,
            "total_fresh_input_tokens": total_fresh,
            "cache_hit_rate": round(total_cached / total_input, 4) if total_input > 0 else 0.0,
            "cost_fresh_input_usd": round(gt_fresh, 6),
            "cost_cached_input_usd": round(gt_cached, 6),
            "cost_output_usd": round(gt_output, 6),
            "total_cost_usd": round(gt_total, 6),
            "cost_without_cache_usd": round(gt_without, 6),
            "total_savings_from_cache_usd": round(gt_savings, 6),
            "savings_percentage": round((gt_savings / gt_without * 100), 2) if gt_without > 0 else 0.0,
            "peak_tokens_per_sec": pipeline_peak,
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Node 4: Hybrid Search on HCC_DX_EMBEDDING
# ─────────────────────────────────────────────────────────────────────────────

def hybrid_search_hcc_node(state: HCCPipelineState) -> HCCPipelineState:
    """
    Batched hybrid search for all diagnosis spans.

    For each chunk of spans (auto-sized by HCCCodeMapper._SEARCH_CHUNK_SIZE):
      1. Collect all enhanced_text values from the spans
      2. Vertex AI call → batch-encode texts into embeddings
      3. Keyword SQL query (LATERAL JOIN across chunk spans)
      4. Semantic SQL query (LATERAL JOIN across chunk embeddings)
      5. RRF fusion per span in Python (in-memory, microseconds)

    Small charts (≤ CFG.SEARCH_CHUNK_SIZE spans) go through in a single
    pass.  Large charts are transparently chunked inside batch_search()
    to stay within Vertex AI payload limits and keep SQL LATERAL JOINs fast.
    """
    logger = logging.getLogger(__name__)
    verbose = state.get("verbose", False)

    if verbose:
        logger.info("=" * 60)
        logger.info("NODE 4: Batched hybrid search on HCC_DX_EMBEDDING")
        logger.info("=" * 60)

    if state.get("error"):
        return state

    spans: List[IndividualDiagnosisSpan] = state.get("individual_diagnosis_spans", [])
    pjt_id: Optional[str] = state.get("pjt_id") or CFG.PJT_ID
    if not spans:
        if verbose:
            logger.warning("  No diagnosis spans to search")
        state["hcc_search_results"] = []
        return state

    try:
        query_texts = []
        for span in spans:
            enhanced = getattr(span, 'enhanced_text', span.diagnosis_text)
            query_texts.append(enhanced if enhanced else span.diagnosis_text)

        chunk_size = CFG.SEARCH_CHUNK_SIZE
        n_chunks = (len(spans) + chunk_size - 1) // chunk_size
        if verbose:
            if n_chunks == 1:
                logger.info(f"  Batch-searching {len(spans)} spans (1 Vertex AI call + 2 SQL queries)...")
            else:
                logger.info(f"  Batch-searching {len(spans)} spans in {n_chunks} chunks of ≤{chunk_size}...")

        mapper = HCCCodeMapper()
        mapper.initialize()
        try:
            batch_results = mapper.batch_search(
                query_texts, top_k=CFG.SEARCH_TOP_K, pjt_id=pjt_id,
            )
        finally:
            mapper.close()

        results = []
        for i, (span, retrievals) in enumerate(zip(spans, batch_results)):
            results.append({
                "span_idx": i,
                "query_original": span.diagnosis_text,
                "query_enhanced": query_texts[i],
                "retrievals": retrievals,
            })

        if verbose:
            for r in results:
                idx = r["span_idx"]
                original = r["query_original"][:40]
                enhanced_str = r["query_enhanced"][:40]
                n_ret = len(r["retrievals"])
                changed = " [ENHANCED]" if enhanced_str.lower() != original.lower() else ""
                logger.info(
                    f"  Span {idx}: \"{original}\" → \"{enhanced_str}\"{changed} → {n_ret} retrievals"
                )

        state["hcc_search_results"] = results
        state["stats"]["hcc_search_spans"] = len(results)
        state["stats"]["hcc_spans_enhanced"] = sum(
            1 for r in results
            if r.get("query_enhanced", "").lower() != r.get("query_original", "").lower()
        )

        return state

    except Exception as e:
        logger.error(f"Batched hybrid search failed: {e}")
        import traceback
        traceback.print_exc()
        state["error"] = str(e)
        return state


# ─────────────────────────────────────────────────────────────────────────────
# Node 5: LLM-Judge with Family Context
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _JudgeResult:
    """Result from the two-stage LLM validation."""
    is_valid: bool
    is_valid_diagnosis: bool
    span_specificity: str           # "generic" or "specific"
    predicted_matches: List[Dict]   # all codes assigned to this span (1 for simple, N for composite)
    match_source: str               # "retrieval", "family", "mixed", or "none"
    reasoning: str                  # Unified judge reasoning
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0


def _unified_judge_match(
    manager: RegionalLLMManager,
    span_text: str,
    search_result: Dict,
    call_records: Optional[List] = None,
) -> Tuple[Dict, int, int, int]:
    """
    Unified LLM judge: evaluates retrievals AND family codes in a single call.

    Uses RegionalLLMManager for multi-region 429 fallback.

    Returns: (parsed_response_dict, input_tokens, output_tokens, cached_tokens)
    """
    retrievals = search_result.get("retrievals", [])
    family_context = search_result.get("family_context", {})

    retrieval_text = ""
    for i, r in enumerate(retrievals, 1):
        retrieval_text += (
            f"\nRetrieval {i}:\n"
            f"  DX Code: {r['dx_cd']}\n"
            f"  Description: {r['dx_dsc']}\n"
            f"  RRF Score: {r['rrf_score']:.4f}\n"
        )
        ann = _get_dx_code_annotations(r["dx_cd"])
        if ann.get("includes"):
            retrieval_text += f"  Also Includes: {'; '.join(ann['includes'])}\n"
        if ann.get("use_additional"):
            retrieval_text += f"  Use Additional: {'; '.join(ann['use_additional'])}\n"

    family_text = ""
    if family_context:
        seen_family_codes: set = set()
        retrieval_codes = {r["dx_cd"] for r in retrievals}
        family_text = "\n\nFAMILY CODES (hierarchically expanded from top retrievals):\n"
        for parent_code, siblings in family_context.items():
            unique_siblings = []
            for s in siblings:
                if s["dx_cd"] not in seen_family_codes and s["dx_cd"] not in retrieval_codes:
                    unique_siblings.append(s)
                    seen_family_codes.add(s["dx_cd"])
            if unique_siblings:
                family_text += f"\n  Family of {parent_code}:\n"
                for s in unique_siblings:
                    family_text += f"    - {s['dx_cd']}: {s['dx_dsc']}\n"
                    fam_ann = _get_dx_code_annotations(s["dx_cd"])
                    if fam_ann.get("includes"):
                        family_text += f"      Also Includes: {'; '.join(fam_ann['includes'])}\n"
                    if fam_ann.get("use_additional"):
                        family_text += f"      Use Additional: {'; '.join(fam_ann['use_additional'])}\n"

    query_enhanced = search_result.get("query_enhanced", span_text)
    user_content = (
        f'DIAGNOSIS TEXT (enhanced, use this for matching):\n'
        f'"{query_enhanced}"\n\n'
        f'Original span text (context only): "{span_text}"\n\n'
        f'HYBRID SEARCH RETRIEVALS:\n{retrieval_text}'
        f'{family_text}'
    )

    schema = {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "is_valid_diagnosis": {"type": "boolean"},
            "span_specificity": {"type": "string", "enum": ["generic", "specific"]},
            "is_valid": {"type": "boolean"},
            "predicted_matches": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "dx_cd": {"type": "string"},
                        "dx_dsc": {"type": "string"},
                        "source_retrieval": {"type": "string"},
                        "source": {"type": "string", "enum": ["retrieval", "family"]},
                    },
                },
                "description": "All codes (retrieval + family) that together fully cover the span",
            },
        },
        "required": [
            "reasoning",
            "is_valid_diagnosis", "span_specificity",
            "is_valid", "predicted_matches",
        ],
    }

    def config_factory(cache_name):
        if cache_name:
            return GenerateContentConfig(
                cached_content=cache_name,
                response_mime_type="application/json",
                response_schema=schema,
                temperature=CFG.LLM_TEMPERATURE,
                max_output_tokens=CFG.LLM_MAX_OUTPUT_TOKENS,
                labels=GCP_LABELS,
            )
        return GenerateContentConfig(
            system_instruction=_HCC_UNIFIED_JUDGE_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=schema,
            temperature=CFG.LLM_TEMPERATURE,
            max_output_tokens=CFG.LLM_MAX_OUTPUT_TOKENS,
            labels=GCP_LABELS,
        )

    _t0 = time.time() if call_records is not None else 0.0
    res = manager.generate_with_fallback(user_content, config_factory)
    _t1 = time.time() if call_records is not None else 0.0

    tok = _extract_token_usage(res)

    if call_records is not None:
        _fresh = tok["input_tokens"] - tok["cached_tokens"]
        _gsu = (_fresh * CFG.GSU_WEIGHT_FRESH_INPUT
                + tok["cached_tokens"] * CFG.GSU_WEIGHT_CACHED_INPUT
                + tok["output_tokens"] * CFG.GSU_WEIGHT_OUTPUT)
        call_records.append({
            "start_time": _t0,
            "end_time": _t1,
            "total_tokens": _gsu,
        })

    parsed = res.parsed if res.parsed and isinstance(res.parsed, dict) else {}
    return parsed, tok["input_tokens"], tok["output_tokens"], tok["cached_tokens"]


def _derive_match_source(matches: List[Dict]) -> str:
    """Derive match_source label from predicted_matches sources."""
    if not matches:
        return "none"
    sources = {m.get("source", "") for m in matches}
    if sources == {"retrieval"}:
        return "retrieval"
    if sources == {"family"}:
        return "family"
    return "mixed"


def _validate_span_unified(
    manager: RegionalLLMManager,
    span_text: str,
    search_result: Dict,
    family_map: Dict[str, List[Dict]],
    call_records: Optional[List] = None,
) -> _JudgeResult:
    """
    Single-stage unified LLM validation for both single and composite multi-code spans.

    1. Look up pre-fetched family codes for each retrieval from *family_map*.
    2. Call the unified LLM judge once with retrievals + family codes.
    3. Filter predicted_matches to codes actually present in the candidate pools.

    Returns a _JudgeResult with predicted_matches (1 code for simple spans, N for
    composite spans) and token usage.
    """
    retrievals = search_result.get("retrievals", [])

    if not retrievals:
        return _JudgeResult(
            is_valid=False, is_valid_diagnosis=True, span_specificity="generic",
            predicted_matches=[], match_source="none",
            reasoning="No retrievals to validate against",
        )

    # ── Look up pre-fetched family codes ───────────────────────────────────
    family_context: Dict[str, List[Dict]] = {}
    family_retrievals_considered: List[str] = []
    for r in retrievals:
        dx_cd = r["dx_cd"]
        family = family_map.get(dx_cd, [])
        family_retrievals_considered.append(dx_cd)
        if family:
            family_context[dx_cd] = family

    search_result["family_context"] = family_context
    search_result["family_retrievals_considered"] = family_retrievals_considered

    # ── Single unified LLM call ───────────────────────────────────────────
    try:
        result, inp, out, cached = _unified_judge_match(
            manager, span_text, search_result,
            call_records=call_records,
        )
    except Exception as e:
        logging.error(f"Unified LLM judge error: {e}")
        return _JudgeResult(
            is_valid=False, is_valid_diagnosis=True, span_specificity="generic",
            predicted_matches=[], match_source="none",
            reasoning=f"LLM judge error: {e}",
            input_tokens=0, output_tokens=0, cached_tokens=0,
        )

    reasoning = result.get("reasoning", "")
    is_valid_dx = result.get("is_valid_diagnosis", True)
    specificity = result.get("span_specificity", "generic")
    is_valid = result.get("is_valid", False)
    matches = result.get("predicted_matches", [])

    if not is_valid_dx:
        return _JudgeResult(
            is_valid=False, is_valid_diagnosis=False, span_specificity=specificity,
            predicted_matches=[], match_source="none",
            reasoning=reasoning,
            input_tokens=inp, output_tokens=out, cached_tokens=cached,
        )

    # Filter to codes that actually appear in retrievals or family pools
    allowed_codes = {r["dx_cd"] for r in retrievals}
    for siblings in family_context.values():
        for sib in siblings:
            allowed_codes.add(sib["dx_cd"])
    matches = [m for m in matches if m.get("dx_cd") in allowed_codes]

    for m in matches:
        m.setdefault("source", "retrieval")
        m.setdefault("source_retrieval", m.get("dx_cd", ""))

    if is_valid and matches:
        return _JudgeResult(
            is_valid=True, is_valid_diagnosis=True, span_specificity=specificity,
            predicted_matches=matches,
            match_source=_derive_match_source(matches),
            reasoning=reasoning,
            input_tokens=inp, output_tokens=out, cached_tokens=cached,
        )

    return _JudgeResult(
        is_valid=False, is_valid_diagnosis=True, span_specificity=specificity,
        predicted_matches=[], match_source="none",
        reasoning=reasoning,
        input_tokens=inp, output_tokens=out, cached_tokens=cached,
    )


def llm_judge_with_family_node(state: HCCPipelineState) -> HCCPipelineState:
    """
    Node 5: Unified LLM-Judge — PARALLELIZED.

    Single-stage judge that sees both retrievals AND family codes in one call.
    Family codes for ALL retrieval DX codes across ALL spans are batch-fetched
    in a single SQL round-trip before the parallel LLM threads start.  Worker
    threads therefore need no DB connection — only the shared Gemini client
    and the pre-computed family map.
    """
    logger = logging.getLogger(__name__)
    verbose = state.get("verbose", False)
    n_workers = state.get("max_workers", 10)

    if verbose:
        logger.info("=" * 60)
        logger.info("NODE 5: Unified LLM-Judge (retrievals + family)")
        logger.info("=" * 60)

    if state.get("error"):
        return state

    spans: List[IndividualDiagnosisSpan] = state.get("individual_diagnosis_spans", [])
    search_results: List[Dict] = state.get("hcc_search_results", [])
    pjt_id: Optional[str] = state.get("pjt_id") or CFG.PJT_ID

    if not spans or not search_results:
        state["validated_spans"] = []
        state["stats"]["valid_hcc_spans"] = 0
        return state

    # ── Batch pre-fetch family codes (1 connection, 1 SQL query) ──────────
    all_retrieval_dx_codes: List[str] = []
    for sr in search_results:
        for r in sr.get("retrievals", []):
            all_retrieval_dx_codes.append(r["dx_cd"])

    family_map: Dict[str, List[Dict]] = {}
    if all_retrieval_dx_codes:
        _family_mapper = HCCCodeMapper()
        _family_mapper.initialize_db_only()
        try:
            family_map = _family_mapper.batch_get_family_codes(
                all_retrieval_dx_codes,
                max_codes=CFG.FAMILY_MAX_CODES,
                pjt_id=pjt_id,
            )
            if verbose:
                logger.info(
                    f"  Batch-fetched family codes for {len(set(all_retrieval_dx_codes))} "
                    f"unique DX codes in 1 SQL query"
                )
        finally:
            _family_mapper.close()

    _judge_manager: Optional[RegionalLLMManager] = None

    try:
        # Only collect per-call timing intervals when token tracking is enabled.
        # None signals the LLM function to skip all timing — zero overhead in prod.
        # list.append() is thread-safe in CPython (GIL) — no lock needed.
        _judge_call_records = [] if state.get("track_token_usage", False) else None

        _judge_manager = RegionalLLMManager(
            model=CFG.GEMINI_MODEL,
            system_prompt=_HCC_UNIFIED_JUDGE_SYSTEM_PROMPT,
            primary_region=CFG.LLM_PRIMARY_REGION,
            secondary_region=CFG.LLM_SECONDARY_REGION,
            verbose=verbose,
        )

        # ── Per-thread worker: no DB needed, family codes pre-fetched ─────
        def validate_single(args):
            idx, span, sr = args
            try:
                jr = _validate_span_unified(
                    _judge_manager, span.diagnosis_text, sr,
                    family_map=family_map,
                    call_records=_judge_call_records,
                )
                return {
                    "span_idx": idx,
                    "span_text": span.diagnosis_text,
                    "query_enhanced": sr.get("query_enhanced", ""),
                    "extraction_reasoning": getattr(span, "extraction_reasoning", ""),
                    "page_number": span.page_number,
                    "para_id": span.para_id,
                    "start_word_idx": span.start_word_idx,
                    "end_word_idx": span.end_word_idx,
                    "coordinates": span.coordinates,
                    "word_bboxes": span.word_bboxes,
                    "is_valid": jr.is_valid,
                    "is_valid_diagnosis": jr.is_valid_diagnosis,
                    "span_specificity": jr.span_specificity,
                    "match_source": jr.match_source,
                    "predicted_matches": jr.predicted_matches,
                    "reasoning": jr.reasoning,
                    "retrievals": sr.get("retrievals", []),
                    "family_context": sr.get("family_context", {}),
                    "family_retrievals_considered": sr.get("family_retrievals_considered", []),
                    "has_meat_tamper_support": span.has_meat_tamper_support,
                    "meat_tamper_criteria_met": span.meat_tamper_criteria_met,
                    "meat_tamper_evidence": span.meat_tamper_evidence,
                    "support_confidence": span.support_confidence,
                    "input_tokens": jr.input_tokens,
                    "output_tokens": jr.output_tokens,
                    "cached_tokens": jr.cached_tokens,
                }
            except Exception as e:
                logger.error(f"  Validation error for span {idx}: {e}")
                return {
                    "span_idx": idx,
                    "span_text": span.diagnosis_text,
                    "query_enhanced": sr.get("query_enhanced", ""),
                    "extraction_reasoning": getattr(span, "extraction_reasoning", ""),
                    "page_number": span.page_number,
                    "para_id": span.para_id,
                    "start_word_idx": span.start_word_idx,
                    "end_word_idx": span.end_word_idx,
                    "coordinates": span.coordinates,
                    "word_bboxes": span.word_bboxes,
                    "is_valid": False,
                    "is_valid_diagnosis": True,
                    "span_specificity": "generic",
                    "match_source": "none",
                    "predicted_matches": [],
                    "reasoning": f"Error: {e}",
                    "retrievals": sr.get("retrievals", []),
                    "family_context": {},
                    "family_retrievals_considered": [],
                    "has_meat_tamper_support": False,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "cached_tokens": 0,
                }

        if verbose:
            logger.info(f"  Validating {len(spans)} spans (workers={n_workers})...")

        validated = [None] * len(spans)
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {
                executor.submit(validate_single, (i, span, sr)): i
                for i, (span, sr) in enumerate(zip(spans, search_results))
            }
            for future in as_completed(futures):
                idx = futures[future]
                validated[idx] = future.result()

        validated = [v for v in validated if v is not None]

        valid_count = sum(1 for v in validated if v["is_valid"])
        retrieval_accepted = sum(1 for v in validated if v["match_source"] == "retrieval")
        family_accepted = sum(1 for v in validated if v["match_source"] == "family")
        mixed_accepted = sum(1 for v in validated if v["match_source"] == "mixed")
        rejected = len(validated) - valid_count
        not_diagnosis = sum(1 for v in validated if not v.get("is_valid_diagnosis", True))

        if verbose:
            logger.info(f"  Total spans: {len(validated)}")
            logger.info(f"  Valid: {valid_count} (retrieval: {retrieval_accepted}, family: {family_accepted}, mixed: {mixed_accepted})")
            logger.info(f"  Rejected: {rejected} (not-diagnosis: {not_diagnosis})")

            logger.info(f"\n{'─'*110}")
            logger.info(f"{'#':<4} {'Status':<8} {'Source':<8} {'Spec':<8} {'DX Codes':<28} {'Span':<35} {'Reasoning':<20}")
            logger.info(f"{'─'*110}")
            for v in validated:
                status = "VALID" if v["is_valid"] else "REJECT"
                source = v["match_source"].upper()
                spec = v.get("span_specificity", "?")[:6]
                pm = v.get("predicted_matches", [])
                dx = ",".join(m["dx_cd"] for m in pm) if pm else "-"
                q = v["span_text"][:32]
                reason = (v.get("reasoning") or "")[:18]
                logger.info(f"{v['span_idx']+1:<4} {status:<8} {source:<8} {spec:<8} {dx:<28} {q:<35} {reason}...")
            logger.info(f"{'─'*110}")

        state["validated_spans"] = validated
        state["stats"]["valid_hcc_spans"] = valid_count
        state["stats"]["hcc_retrieval_accepted"] = retrieval_accepted
        state["stats"]["hcc_family_accepted"] = family_accepted
        state["stats"]["hcc_mixed_accepted"] = mixed_accepted
        state["stats"]["hcc_rejected"] = rejected
        state["stats"]["hcc_not_diagnosis"] = not_diagnosis

        if state.get("track_token_usage", False):
            judge_tokens = _new_token_usage_record()
            for v in validated:
                inp = v.get("input_tokens", 0)
                out = v.get("output_tokens", 0)
                cached_t = v.get("cached_tokens", 0)
                if inp or out:
                    judge_tokens["calls"] += 1
                    judge_tokens["input_tokens"] += inp
                    judge_tokens["output_tokens"] += out
                    judge_tokens["cached_tokens"] += cached_t
            judge_tokens["peak_tokens_per_sec"] = _compute_peak_tokens_per_sec(_judge_call_records or [])
            if "token_usage" not in state["stats"]:
                state["stats"]["token_usage"] = {}
            state["stats"]["token_usage"]["hcc_llm_judge"] = judge_tokens

        return state

    except Exception as e:
        logger.error(f"LLM-Judge failed: {e}")
        import traceback
        traceback.print_exc()
        state["error"] = str(e)
        return state

    finally:
        if _judge_manager is not None:
            _judge_manager.close()


# ─────────────────────────────────────────────────────────────────────────────
# Node 6: Build Output
# ─────────────────────────────────────────────────────────────────────────────

def build_hcc_output_node(state: HCCPipelineState) -> HCCPipelineState:
    """Build final output JSON from validated spans with full retrieval + family detail."""
    logger = logging.getLogger(__name__)
    verbose = state.get("verbose", False)

    if verbose:
        logger.info("=" * 60)
        logger.info("NODE 6: Build HCC output")
        logger.info("=" * 60)

    if state.get("error"):
        return state

    validated = state.get("validated_spans", [])
    valid_spans = [v for v in validated if v["is_valid"]]
    rejected_spans_raw = [v for v in validated if not v["is_valid"]]

    evidence_spans_output = []
    for i, v in enumerate(valid_spans):
        match_source = v.get("match_source", "")
        # Enrich predicted_matches: surface use_additional as a dedicated field
        # and store all annotations in code_info for reference.
        predicted_matches = []
        for m in v.get("predicted_matches", []):
            pm_entry = dict(m)
            ann = _get_dx_code_annotations(m.get("dx_cd", ""))
            if ann:
                pm_entry["code_info"] = ann
                if ann.get("use_additional"):
                    pm_entry["use_additional"] = ann["use_additional"]
            predicted_matches.append(pm_entry)

        # All retrievals with full detail + ICD-10 annotations
        all_retrievals = []
        for r in v.get("retrievals", []):
            ret_entry = {
                "dx_cd": r["dx_cd"],
                "dx_dsc": r["dx_dsc"],
                "rrf_score": r["rrf_score"],
                "keyword_rank": r.get("keyword_rank"),
                "semantic_rank": r.get("semantic_rank"),
                "semantic_score": r.get("semantic_score"),
            }
            ann = _get_dx_code_annotations(r["dx_cd"])
            if ann:
                ret_entry["code_info"] = ann
            all_retrievals.append(ret_entry)

        # Family context detail: which retrievals were expanded, and all their family codes
        # Each family code entry is enriched with ICD-10 annotations when available.
        family_retrievals_considered = v.get("family_retrievals_considered", [])
        family_context_raw = v.get("family_context", {})
        family_expansion_detail = {}
        for ret_code in family_retrievals_considered:
            raw_siblings = family_context_raw.get(ret_code, [])
            enriched_siblings = []
            for sib in raw_siblings:
                sib_entry = dict(sib)
                ann = _get_dx_code_annotations(sib["dx_cd"])
                if ann:
                    sib_entry["code_info"] = ann
                enriched_siblings.append(sib_entry)
            family_expansion_detail[ret_code] = enriched_siblings

        evidence_spans_output.append({
            "span_id": f"span_{i}",
            "span_text": v["span_text"],
            "query_enhanced": v.get("query_enhanced", ""),
            "extraction_reasoning": v.get("extraction_reasoning", ""),
            "page_number": v.get("page_number"),
            "para_id": v.get("para_id"),
            "start_word_idx": v.get("start_word_idx"),
            "end_word_idx": v.get("end_word_idx"),

            "predicted_matches": predicted_matches,
            "code_source": match_source,
            "span_specificity": v.get("span_specificity", ""),

            "all_retrievals": all_retrievals,
            "family_retrievals_considered": family_retrievals_considered,
            "family_expansion_detail": family_expansion_detail,

            "reasoning": v.get("reasoning", ""),

            "is_risk_adjustable": v.get("has_meat_tamper_support", False),
            "has_meat_tamper_support": v.get("has_meat_tamper_support", False),
            "meat_tamper_criteria_met": v.get("meat_tamper_criteria_met"),
            "meat_tamper_evidence": v.get("meat_tamper_evidence"),

            "coordinates": v.get("coordinates"),
            "word_bboxes": v.get("word_bboxes", []),
        })

    # Clinical summary — count every code across all predicted_matches in every span
    code_counts: Dict[str, int] = {}
    for s in evidence_spans_output:
        for m in s.get("predicted_matches", []):
            code = m.get("dx_cd", "")
            if code:
                code_counts[code] = code_counts.get(code, 0) + 1

    clinical_summary = {
        "total_valid_spans": len(valid_spans),
        "unique_codes": len(code_counts),
        "codes": [
            {"dx_cd": c, "count": n}
            for c, n in sorted(code_counts.items(), key=lambda x: -x[1])
        ],
    }

    # Build rejected spans with full reasoning and location info
    rejected_spans_output = []
    for v in rejected_spans_raw:
        rejection_reason = "unknown"
        if not v.get("is_valid_diagnosis", True):
            rejection_reason = "not_a_diagnosis"
        elif v.get("match_source") == "none":
            rejection_reason = "no_matching_code"

        family_context_raw = v.get("family_context", {})
        family_retrievals_considered = v.get("family_retrievals_considered", [])
        family_expansion_detail = {}
        for ret_code in family_retrievals_considered:
            raw_siblings = family_context_raw.get(ret_code, [])
            enriched_siblings = []
            for sib in raw_siblings:
                sib_entry = dict(sib)
                ann = _get_dx_code_annotations(sib["dx_cd"])
                if ann:
                    sib_entry["code_info"] = ann
                enriched_siblings.append(sib_entry)
            family_expansion_detail[ret_code] = enriched_siblings

        rejected_all_retrievals = []
        for r in v.get("retrievals", []):
            ret_entry = {"dx_cd": r["dx_cd"], "dx_dsc": r["dx_dsc"], "rrf_score": r["rrf_score"]}
            ann = _get_dx_code_annotations(r["dx_cd"])
            if ann:
                ret_entry["code_info"] = ann
            rejected_all_retrievals.append(ret_entry)

        rejected_spans_output.append({
            "span_text": v["span_text"],
            "query_enhanced": v.get("query_enhanced", ""),
            "extraction_reasoning": v.get("extraction_reasoning", ""),
            "page_number": v.get("page_number"),
            "para_id": v.get("para_id"),
            "start_word_idx": v.get("start_word_idx"),
            "end_word_idx": v.get("end_word_idx"),
            "rejection_reason": rejection_reason,
            "span_specificity": v.get("span_specificity", ""),
            "is_valid_diagnosis": v.get("is_valid_diagnosis", True),
            "reasoning": v.get("reasoning", ""),
            "all_retrievals": rejected_all_retrievals,
            "family_retrievals_considered": family_retrievals_considered,
            "family_expansion_detail": family_expansion_detail,
            "coordinates": v.get("coordinates"),
            "word_bboxes": v.get("word_bboxes", []),
        })

    stats = state.get("stats", {})
    output = PipelineOutput(
        chart_id=state.get("chart_id", ""),
        processed_at=datetime.now().isoformat(),
        total_pages=stats.get("total_pages", 0),
        total_paragraphs=stats.get("total_paragraphs", 0),
        classification_summary=stats.get("classification_summary", {}),
        diagnosis_paragraphs=stats.get("diagnosis_paragraphs_count", 0),
        total_spans=len(validated),
        valid_evidence_spans=len(valid_spans),
        unique_codes=len(code_counts),
        evidence_spans=evidence_spans_output,
        clinical_summary=clinical_summary,
    )

    # Attach rejected_spans to the output for downstream serialization
    state["rejected_spans"] = rejected_spans_output
    state["output"] = output
    return state


# ─────────────────────────────────────────────────────────────────────────────
# Build Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def build_hcc_pipeline(include_support: bool = False) -> Any:
    """
    Build the HCC inference LangGraph.

    Nodes:
        parse_hocr → classify_paragraphs → extract_diagnosis_spans
        → correlation_node → hybrid_search_hcc → llm_judge_with_family → build_output
    """
    logger = logging.getLogger(__name__)
    mode = "MEAT/TAMPER" if include_support else "DX-Only"
    logger.info(f"Building HCC LangGraph pipeline ({mode})...")

    workflow = StateGraph(HCCPipelineState)

    workflow.add_node("parse_hocr", parse_hocr_node)
    workflow.add_node("classify_paragraphs", classify_paragraphs_node)
    workflow.add_node("extract_diagnosis_spans", hcc_extract_diagnosis_spans_node)

    if include_support:
        workflow.add_node("correlation_node", meat_tamper_correlation_node)
    else:
        workflow.add_node("correlation_node", bypass_support_correlation_node)

    workflow.add_node("hybrid_search_hcc", hybrid_search_hcc_node)
    workflow.add_node("llm_judge_with_family", llm_judge_with_family_node)
    workflow.add_node("build_output", build_hcc_output_node)

    workflow.set_entry_point("parse_hocr")
    workflow.add_edge("parse_hocr", "classify_paragraphs")
    workflow.add_edge("classify_paragraphs", "extract_diagnosis_spans")
    workflow.add_edge("extract_diagnosis_spans", "correlation_node")
    workflow.add_edge("correlation_node", "hybrid_search_hcc")
    workflow.add_edge("hybrid_search_hcc", "llm_judge_with_family")
    workflow.add_edge("llm_judge_with_family", "build_output")
    workflow.add_edge("build_output", END)

    logger.info(
        "  Pipeline: parse_hocr → classify_paragraphs → hcc_extract_spans"
        " → correlation → hybrid_search_hcc → two_stage_llm_judge → build_output"
    )

    return workflow.compile()


# ─────────────────────────────────────────────────────────────────────────────
# Run Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_hcc_pipeline(
    hocr_uri: str,
    output_dir: str,
    verbose: bool = False,
    include_support: bool = False,
    track_token_usage: bool = False,
    track_cost: bool = False,
) -> Dict:
    """
    Run the HCC inference pipeline end-to-end.

    Args:
        hocr_uri: Path to hOCR file (local or gs://)
        output_dir: Directory for output JSON files
        verbose: Enable verbose/debug logging
        include_support: If True, run MEAT/TAMPER correlation
        track_token_usage: If True, include raw token counts in output
        track_cost: If True, compute USD cost breakdown per span and per node

    Returns:
        Pipeline output as dict
    """
    logger = logging.getLogger(__name__)

    os.makedirs(output_dir, exist_ok=True)

    # When cost tracking is enabled, always track tokens (needed for all nodes)
    if track_cost:
        track_token_usage = True

    mode_str = "MEAT/TAMPER" if include_support else "DX-Only"

    logger.info("=" * 80)
    logger.info("HCC INFERENCE LANGGRAPH PIPELINE")
    logger.info(f"({mode_str} | Table: {CFG.PG_SCHEMA}.{CFG.TABLE_NAME})")
    logger.info("=" * 80)
    logger.info(f"Input: {hocr_uri}")
    logger.info(f"Output: {output_dir}")
    logger.info(f"Embedding model: {CFG.EMBEDDING_MODEL}")
    logger.info(f"LLM model: {CFG.GEMINI_MODEL}")
    logger.info(f"Top-K retrievals: {CFG.SEARCH_TOP_K}")
    logger.info(f"Family max codes per retrieval: {CFG.FAMILY_MAX_CODES}")
    logger.info(f"Family expansion: all retrievals")
    logger.info(f"RRF weights: semantic={CFG.RRF_SEMANTIC_WEIGHT}, keyword={CFG.RRF_KEYWORD_WEIGHT}")
    logger.info("=" * 80)

    hocr_content = gcs_read_text(hocr_uri)
    chart_id = extract_chart_id_from_path(hocr_uri)
    safe_chart_id = re.sub(r'[^\w\-]', '_', chart_id)
    logger.info(f"  Chart ID: {chart_id}")
    logger.info(f"  Content length: {len(hocr_content):,} characters")

    pipeline = build_hcc_pipeline(include_support=include_support)

    initial_state: HCCPipelineState = {
        "hocr_content": hocr_content,
        "chart_id": chart_id,
        "verbose": verbose,
        "track_token_usage": track_token_usage,
        "track_cost": track_cost,
        "max_workers": CFG.DEFAULT_PIPELINE_WORKERS,
        "pages": {},
        "all_paragraphs": [],
        "diagnosis_paragraphs": [],
        "support_paragraphs": [],
        "other_paragraphs": [],
        "correlated_diagnoses": [],
        "individual_diagnosis_spans": [],
        "hcc_search_results": [],
        "validated_spans": [],
        "rejected_spans": [],
        "output": None,
        "stats": {},
        "error": None,
    }

    logger.info(f"\nExecuting pipeline (workers={CFG.DEFAULT_PIPELINE_WORKERS})...")
    final_state = pipeline.invoke(initial_state)

    if final_state.get("error"):
        raise RuntimeError(f"Pipeline failed: {final_state['error']}")

    output = final_state.get("output")
    if not output:
        raise RuntimeError("Pipeline completed but no output generated")

    output_dict = {
        "chart_id": output.chart_id,
        "processed_at": output.processed_at,
        "pipeline_type": "hcc_langgraph_two_stage_judge",
        "embedding_model": CFG.EMBEDDING_MODEL,
        "llm_model": CFG.GEMINI_MODEL,
        "table": f"{CFG.PG_SCHEMA}.{CFG.TABLE_NAME}",
        "clinical_summary": output.clinical_summary,
        "evidence_spans": output.evidence_spans,
        "rejected_spans": final_state.get("rejected_spans", []),
        "classification_summary": output.classification_summary,
        "stats": {
            "total_pages": output.total_pages,
            "total_paragraphs": output.total_paragraphs,
            "total_spans": output.total_spans,
            "valid_evidence_spans": output.valid_evidence_spans,
            "unique_codes": output.unique_codes,
            "hcc_retrieval_accepted": final_state["stats"].get("hcc_retrieval_accepted", 0),
            "hcc_family_accepted": final_state["stats"].get("hcc_family_accepted", 0),
            "hcc_rejected": final_state["stats"].get("hcc_rejected", 0),
            "hcc_not_diagnosis": final_state["stats"].get("hcc_not_diagnosis", 0),
        },
    }

    token_usage = final_state.get("stats", {}).get("token_usage", {})

    if track_token_usage and token_usage:
        output_dict["token_usage"] = token_usage

    if track_cost and token_usage:
        output_dict["cost_breakdown"] = _compute_hcc_cost(token_usage)

    # Save results
    results_path = os.path.join(output_dir, f"{safe_chart_id}_hcc_results.json")
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(output_dict, f, indent=2, ensure_ascii=False)
    logger.info(f"\nResults saved to: {results_path}")

    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("HCC PIPELINE COMPLETE")
    logger.info("=" * 80)
    logger.info(f"Total pages: {output.total_pages}")
    logger.info(f"Total paragraphs: {output.total_paragraphs}")
    logger.info(f"Total spans: {output.total_spans}")
    logger.info(f"Valid evidence spans: {output.valid_evidence_spans}")
    logger.info(f"  Retrieval-match: {final_state['stats'].get('hcc_retrieval_accepted', 0)}")
    logger.info(f"  Family-match: {final_state['stats'].get('hcc_family_accepted', 0)}")
    logger.info(f"  Rejected: {final_state['stats'].get('hcc_rejected', 0)}")
    logger.info(f"  Not-diagnosis: {final_state['stats'].get('hcc_not_diagnosis', 0)}")
    logger.info(f"Unique codes: {output.unique_codes}")

    if track_cost and "cost_breakdown" in output_dict:
        per_node = output_dict["cost_breakdown"]["per_node"]
        totals = output_dict["cost_breakdown"]["totals"]
        logger.info(f"\n{'─'*60}")
        logger.info("COST BREAKDOWN (per node)")
        logger.info(f"{'─'*60}")
        for node_name, node_cost in per_node.items():
            logger.info(
                f"  {node_name}: {node_cost['calls']} calls, "
                f"{node_cost['input_tokens']:,} in / {node_cost['output_tokens']:,} out, "
                f"${node_cost['cost_total_usd']:.6f}"
            )
        logger.info(f"{'─'*60}")
        logger.info("COST TOTALS (entire pipeline)")
        logger.info(f"{'─'*60}")
        logger.info(f"  Total LLM calls:       {totals['total_llm_calls']}")
        logger.info(f"  Input tokens:          {totals['total_input_tokens']:,}")
        logger.info(f"    Fresh:               {totals['total_fresh_input_tokens']:,}")
        logger.info(f"    Cached:              {totals['total_cached_tokens']:,} ({totals['cache_hit_rate']:.1%})")
        logger.info(f"  Output tokens:         {totals['total_output_tokens']:,}")
        logger.info(f"  Total cost:            ${totals['total_cost_usd']:.6f}")
        logger.info(f"  Without caching:       ${totals['cost_without_cache_usd']:.6f}")
        logger.info(f"  Savings from cache:    ${totals['total_savings_from_cache_usd']:.6f} ({totals['savings_percentage']:.1f}%)")
        logger.info(f"{'─'*60}")

    logger.info("=" * 80)

    return output_dict


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='HCC Inference LangGraph — Hybrid Search + Family Expansion',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # DX-Only mode (default):
  python -m hcc_inference_langgraph --hocr-uri ./data/chart.hocr --output-dir ./output/

  # With MEAT/TAMPER support correlation:
  python -m hcc_inference_langgraph --hocr-uri ./data/chart.hocr --output-dir ./output/ --with-support

  # Verbose with token tracking:
  python -m hcc_inference_langgraph --hocr-uri ./data/chart.hocr --output-dir ./output/ -v --track-tokens

  # Full cost breakdown (per span + per node + totals):
  python -m hcc_inference_langgraph --hocr-uri ./data/chart.hocr --output-dir ./output/ --track-cost
        """,
    )

    parser.add_argument('--hocr-uri', required=True,
                        help='Path to hOCR file (local or gs://)')
    parser.add_argument('--output-dir', '-o', required=True,
                        help='Output directory for result JSON files')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Enable verbose/debug logging')
    parser.add_argument('--with-support', action='store_true', default=False,
                        help='Enable MEAT/TAMPER support correlation')
    parser.add_argument('--track-tokens', action='store_true',
                        help='Include raw token counts in output JSON')
    parser.add_argument('--track-cost', action='store_true',
                        help='Compute per-span and per-node USD cost breakdown')
    parser.add_argument('--log-file', '-l', default=None,
                        help='Log file path (default: auto in output-dir when verbose)')

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    temp_chart_id = re.sub(r'[^\w\-]', '_', extract_chart_id_from_path(args.hocr_uri))

    level = logging.DEBUG if args.verbose else logging.INFO
    handlers = [logging.StreamHandler()]

    if args.log_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.log_file)) or ".", exist_ok=True)
        handlers.append(logging.FileHandler(args.log_file))
    elif args.verbose:
        log_path = os.path.join(args.output_dir, f"{temp_chart_id}_hcc_pipeline.log")
        handlers.append(logging.FileHandler(log_path))

    logging.basicConfig(level=level, format='%(asctime)s | %(levelname)s | %(message)s', handlers=handlers)
    logging.getLogger('google').setLevel(logging.ERROR)
    logging.getLogger('google_genai').setLevel(logging.ERROR)
    logging.getLogger('httpx').setLevel(logging.WARNING)

    try:
        result = run_hcc_pipeline(
            hocr_uri=args.hocr_uri,
            output_dir=args.output_dir,
            verbose=args.verbose,
            include_support=args.with_support,
            track_token_usage=args.track_tokens,
            track_cost=args.track_cost,
        )

        print(f"\nPipeline complete!")
        print(f"  Output: {args.output_dir}")
        print(f"  Valid spans: {result['stats']['valid_evidence_spans']}")
        print(f"  Unique codes: {result['stats']['unique_codes']}")
        print(f"  Retrieval-match: {result['stats']['hcc_retrieval_accepted']}")
        print(f"  Family-match: {result['stats']['hcc_family_accepted']}")
        print(f"  Rejected: {result['stats']['hcc_rejected']}")
        print(f"  Not-diagnosis: {result['stats']['hcc_not_diagnosis']}")

        if args.track_cost and "cost_breakdown" in result:
            totals = result["cost_breakdown"]["totals"]
            print(f"\n  Cost: ${totals['total_cost_usd']:.6f} "
                  f"(saved ${totals['total_savings_from_cache_usd']:.6f} from caching)")

        return 0

    except Exception as e:
        logging.error(f"Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
