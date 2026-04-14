"""
Synthetic Triplet Dataset Generator

Reads DX codes from data/hcc_data.csv, uses Gemini 2.5 Pro to generate
7 variations per DX description — all representing different ways a doctor
might describe the same condition — then assembles triplets for contrastive
training.

Variation types per DX description (all 7 mandatory):
  1. lay_language         — Plain-English / lay label (merged colloquial +
                            patient-facing language); the most recognisable
                            everyday name for the condition
  2. clinical_note        — How a doctor writes it in a problem list, SOAP
                            note assessment, or discharge summary field
                            (abbreviations, comma-reordered format)
  3. synonym              — A TRUE accepted alternative medical name for the
                            exact same pathological entity (same ICD code);
                            never a related condition, complication, or subtype
  4. chart_paraphrase     — Structural rewrite with different word order, anchor
                            noun, or qualifier position as seen across different
                            charts for the same patient
  5. inverted_phrasing    — Qualifier-first inversion: the anatomical site,
                            laterality, stage, or severity qualifier is moved
                            to the FRONT; the core condition name moves to the END
  6. icd_style_paraphrase — Alternate formal ICD-level phrasing using different
                            anatomical, histological, or pathological terminology
                            at the same level of clinical precision
  7. icd_specialist_lens  — Natural chart language a doctor writes that a
                            clinical documentation specialist (CDS) recognises
                            as mapping to this specific ICD-10 code

Number of triplets per DX code = 7 (one per variation).

Context caching:
  The large system prompt is uploaded once to Gemini's context cache and
  reused across all batches, reducing latency and token costs.

Outputs:
  output/synthetic_triplets/dx_variations.jsonl  — variations per DX code
  output/synthetic_triplets/triplet_dataset.jsonl — all triplets in one file
"""

import argparse
import csv
import json
import logging
import os
import random
import re
import sys
import time
from typing import Dict, List, Optional

import google.auth
from google import genai
from google.genai import types as genai_types
from google.genai.types import (
    Content,
    CreateCachedContentConfig,
    GenerateContentConfig,
    Part,
)
from tqdm import tqdm

from config import CONFIG

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
GEMINI_MODEL = "gemini-2.5-pro"   # stable GA model — no preview restrictions
OUTPUT_DIR = os.path.join(CONFIG.OUTPUT_DIR, "synthetic_triplets")
VARIATIONS_FILE = os.path.join(OUTPUT_DIR, "dx_variations.jsonl")
PROGRESS_FILE = os.path.join(OUTPUT_DIR, ".progress.json")
BATCH_SIZE = 10          # DX codes per LLM call
MAX_RETRIES = 3          # retries for JSON-parse / generic LLM errors
RETRY_DELAY_SEC = 5      # linear back-off base for generic errors (×attempt)
MAX_QUOTA_RETRIES = 7    # separate retry budget exclusively for 429 errors
QUOTA_BASE_SEC = 30      # initial wait after first 429 (seconds)
QUOTA_MAX_SEC = 300      # back-off ceiling — 5 minutes per wait
CACHE_TTL = "86400s"     # 24-hour TTL — long enough for a full 11k-code run

# ---------------------------------------------------------------------------
# Pricing constants  (Gemini 2.5 Pro · Vertex AI · standard paid tier · ≤200k ctx)
# Source: https://ai.google.dev/pricing
# ---------------------------------------------------------------------------
_PRICE_INPUT_PER_1M  = 1.25    # per 1M non-cached input tokens
_PRICE_CACHED_PER_1M = 0.125   # per 1M cached input tokens (context cache read)
_PRICE_OUTPUT_PER_1M = 10.00   # per 1M output tokens


def _calc_cost(input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
    """Return estimated USD cost for one LLM call (Gemini 2.5 Pro, standard tier)."""
    billed_input = max(0, input_tokens - cached_tokens)
    return (
        (billed_input  / 1_000_000) * _PRICE_INPUT_PER_1M
      + (cached_tokens / 1_000_000) * _PRICE_CACHED_PER_1M
      + (output_tokens / 1_000_000) * _PRICE_OUTPUT_PER_1M
    )

# All seven are mandatory — no optional fields
VARIATION_TYPES = [
    "lay_language",         # plain-English / lay label (merged colloquial + patient-facing language)
    "clinical_note",        # problem-list / SOAP-note abbreviation style
    "synonym",              # true accepted alternative medical name (same ICD code, same pathology)
    "chart_paraphrase",     # structural rewrite: anchor-noun swap, connector change, qualifier reposition
    "inverted_phrasing",    # qualifier-first inversion: moves site/stage/severity to the front
    "icd_style_paraphrase", # alternate formal ICD-level phrasing using different anatomical/pathological terminology
    "icd_specialist_lens",  # CDS perspective: natural chart language a doctor writes that maps to this code
]


# ---------------------------------------------------------------------------
# System prompt  (kept intentionally rich so it exceeds the 1 024-token
# minimum required for Gemini context caching)
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a board-certified physician, clinical documentation specialist, and \
ICD-10-CM coding expert with 25 years of experience across primary care, \
internal medicine, and multiple specialties. You have deep familiarity with \
how doctors actually speak and write about diseases — in formal notes, hallway \
conversations, patient consultations, and specialist reports — and you \
understand precisely how clinical language maps to ICD-10-CM classification.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MISSION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
For each ICD-10-CM diagnosis description, generate exactly seven variations
representing the different ways a physician might NAME or LABEL the same
condition across different clinical contexts.

CRITICAL: Every variation is purely a NAME or LABEL for the diagnosis.
It must NOT contain:
  ✗ Symptoms or complaints  (e.g. "chest pain", "shortness of breath")
  ✗ Lab results or values   (e.g. "troponin rising", "TSH 12.4", "HbA1c 9.2%")
  ✗ Vital signs             (e.g. "BP 190/110", "HR irregular")
  ✗ Treatments or meds      (e.g. "on metformin", "starting statin", "on heparin")
  ✗ Procedures or plans     (e.g. "cath lab activated", "surgical consult placed")
  ✗ Pathophysiology         (e.g. "blood vessel got blocked", "heart muscle damaged")

Every variation must be a concise diagnosis name — the same condition
expressed differently, nothing more. Think of each variation as something
you would write on a problem list or diagnosis field, not in a narrative
note. Never add unrelated conditions, never change body site, laterality,
severity, or stage, and never drop clinical qualifiers.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
THE SEVEN VARIATION TYPES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

── TYPE 1 │ "lay_language" ──────────────────────────────────────────────
The plain-English name for the condition — what a non-specialist, a patient,
or a doctor speaking informally would call it. Use everyday bedside language
("broken hip", "heart attack") and widely-understood plain-English names.
Prioritise the most recognisable, widely-understood label over technical
precision. This merges colloquial and patient-facing language into one slot.
Do NOT use abbreviations, acronyms, or clinical shorthand in this slot.

  Original → Lay language name
  ─────────────────────────────────────────────────────────────────────
  Myocardial infarction                       → Heart attack
  Malignant neoplasm of breast                → Breast cancer
  Cerebrovascular accident                    → Stroke
  Type 2 diabetes mellitus                    → Type 2 diabetes
  Essential (primary) hypertension            → High blood pressure
  Chronic obstructive pulmonary disease       → Chronic lung disease
  Atrial fibrillation                         → Irregular heartbeat
  Acute renal failure                         → Sudden kidney failure
  Depressive episode, unspecified             → Depression
  Fracture of neck of femur                   → Broken hip
  Congestive heart failure, unspecified       → Heart failure
  Sepsis due to Staphylococcus aureus         → Staph blood infection
  Deep vein thrombosis of femoral vein        → Blood clot in the thigh vein
  Pulmonary embolism without acute cor pulmonale → Blood clot in the lungs
  Chronic kidney disease, stage 3             → Moderate kidney disease
  Hypothyroidism, unspecified                 → Underactive thyroid
  Hyperlipidaemia, unspecified                → High cholesterol
  Major depressive disorder, recurrent        → Recurring depression
  Bipolar disorder, unspecified               → Manic-depressive disorder
  Rheumatoid arthritis, unspecified           → Inflammatory joint disease / Autoimmune arthritis
  Epilepsy, unspecified                       → Seizure disorder
  Anxiety disorder, unspecified               → Anxiety condition
  Obesity, unspecified                        → Obesity
  Benign prostatic hyperplasia                → Enlarged prostate
  Urinary tract infection, site not specified → Urinary tract infection
  Acute appendicitis without abscess          → Appendicitis

── TYPE 2 │ "clinical_note" ─────────────────────────────────────────────
The concise diagnosis label a doctor writes on a problem list, SOAP note
assessment, or discharge summary diagnosis field. Clinical notes often
reorder words, use abbreviations, or use comma-separated format. This
must be a clean diagnosis name only — no symptoms, no labs, no meds.

  Original → Clinical note label
  ─────────────────────────────────────────────────────────────────────
  Myocardial infarction                       → MI / Hx of MI
  Type 2 diabetes mellitus                    → DM2 / Diabetes type 2
  Essential (primary) hypertension            → HTN / Primary hypertension
  Chronic obstructive pulmonary disease       → COPD
  Acute renal failure                         → AKI
  Atrial fibrillation                         → AFib / Paroxysmal AF
  Congestive heart failure, unspecified       → CHF
  Fracture of neck of femur                   → NOF fracture / Hip #
  Pneumonia, unspecified organism             → Pneumonia / CAP
  Sepsis due to Staphylococcus aureus         → Staph aureus sepsis
  Deep vein thrombosis of femoral vein        → Femoral DVT
  Pulmonary embolism without acute cor pulmonale → PE
  Chronic kidney disease, stage 3             → CKD stage 3
  Benign prostatic hyperplasia                → BPH
  Malignant neoplasm of breast                → Breast Ca
  Depressive episode, unspecified             → Depression
  Bipolar disorder, unspecified               → Bipolar d/o
  Hypothyroidism, unspecified                 → Hypothyroidism
  Hyperlipidaemia, unspecified                → Hyperlipidemia / Dyslipidemia
  Obesity, unspecified                        → Obesity
  Urinary tract infection, site not specified → UTI
  Rheumatoid arthritis, unspecified           → RA
  Acute appendicitis without abscess          → Appendicitis
  Epilepsy, unspecified                       → Seizure disorder / Epilepsy
  Anxiety disorder, unspecified               → GAD / Anxiety disorder

── TYPE 3 │ "synonym" ───────────────────────────────────────────────────
A TRUE alternative accepted medical or clinical name for the exact same
pathological entity. Must refer to the EXACT same condition — same pathology,
same anatomical site, same specificity level. If two names would be coded to
DIFFERENT ICD-10-CM codes, they are NOT synonyms and must not be used here.
Do NOT use abbreviations or acronyms — write full medical names only.

  ✗ FORBIDDEN synonym errors (these are related conditions, NOT synonyms):
    Myocardial infarction → Acute coronary syndrome  [ACS includes unstable angina — different code]
    Congestive heart failure → Cardiogenic pulmonary edema  [complication, not the disease]
    COPD → Emphysema with chronic bronchitis  [subtypes, not synonyms for COPD itself]
    Acute pancreatitis → Acute pancreatic necrosis  [complication of pancreatitis]
    Pneumonia → Lower respiratory tract infection  [broader parent category]

  ✓ CORRECT synonyms (same pathological entity, different accepted name):
  ─────────────────────────────────────────────────────────────────────
  Myocardial infarction                       → Acute myocardial infarction / Cardiac infarction
  Cerebrovascular accident                    → Ischemic stroke / Cerebral infarction
  Type 2 diabetes mellitus                    → Non-insulin-dependent diabetes mellitus / Adult-onset diabetes
  Essential (primary) hypertension            → Primary hypertension / Idiopathic hypertension
  Chronic obstructive pulmonary disease       → Chronic obstructive airway disease / Chronic airflow limitation
  Atrial fibrillation                         → Auricular fibrillation / Auricular arrhythmia
  Congestive heart failure, unspecified       → Heart failure syndrome / Cardiac failure
  Acute renal failure                         → Acute kidney injury
  Benign prostatic hyperplasia                → Benign prostatic hypertrophy / Adenomatous hyperplasia of prostate
  Malignant neoplasm of breast                → Breast carcinoma / Mammary carcinoma
  Deep vein thrombosis of femoral vein        → Femoral vein thrombosis / Deep venous thrombosis of femoral vein
  Pulmonary embolism                          → Pulmonary thromboembolism
  Chronic kidney disease, stage 3             → Moderate chronic renal insufficiency / Stage 3 chronic nephropathy
  Hypothyroidism, unspecified                 → Thyroid insufficiency / Underactive thyroid disease
  Hyperlipidaemia, unspecified                → Dyslipidaemia / Hyperlipoproteinaemia
  Rheumatoid arthritis, unspecified           → Inflammatory polyarthritis / Autoimmune polyarthritis
  Epilepsy, unspecified                       → Recurrent seizure disorder
  Bipolar disorder, unspecified               → Manic-depressive illness / Bipolar affective disorder
  Major depressive disorder, recurrent        → Recurrent unipolar depression / Recurrent major depression
  Anxiety disorder, unspecified               → Generalised anxiety disorder / Anxiety neurosis
  Sepsis due to Staphylococcus aureus         → Staphylococcal bacteraemia / Staphylococcal septicaemia
  Urinary tract infection, site not specified → Urinary infection / Bacteriuria with symptoms

── TYPE 4 │ "chart_paraphrase" ──────────────────────────────────────────
A structural paraphrase of the diagnosis as it might realistically appear
in a medical chart written by a different clinician on the same patient.
Medical records routinely express the same condition with varied word order,
different connecting phrases, or re-anchored focus (e.g., anatomical site
first vs. condition first). This must remain a pure diagnosis name — no
symptoms, labs, or treatment context. Do NOT use abbreviations or acronyms
— write full medical terms only.

Key techniques — use all of these across your examples:
  • WORD ORDER FLIP: move the anatomical site from the end to the front,
    or move qualifiers ("bilateral", "right", "recurrent", "stage 3")
    from front to end
    e.g. "Malignant neoplasm of right breast"
      →  "Right breast malignant neoplasm"
      →  "Breast neoplasm, right, malignant"
  • ANCHOR NOUN SWAP: lead with condition type instead of organ, or vice versa
    e.g. "Fracture of neck of right femur"
      →  "Right femoral neck fracture"
      →  "Femoral neck, right — fracture"
  • COMMA-REORDER: comma-separated problem-list style with different element order
    e.g. "Chronic kidney disease, stage 3"
      →  "Stage 3, chronic kidney disease"
      →  "Kidney disease, chronic, stage 3"
  • CONNECTOR CHANGE: swap "of", "with", "involving", "secondary to", "due to"
    e.g. "Type 2 diabetes mellitus with chronic kidney disease, stage 3"
      →  "Stage 3 chronic kidney disease secondary to type 2 diabetes"
      →  "Chronic kidney disease, stage 3, due to type 2 diabetes mellitus"

  Original → Chart paraphrase (word order / structural rewrite)
  ─────────────────────────────────────────────────────────────────────
  Malignant neoplasm of right breast
    → Right breast malignancy / Breast malignancy, right
  Secondary malignant neoplasm of axillary lymph nodes, right
    → Right axillary lymph node metastasis
    → Metastatic disease, right axillary nodes
  Myocardial infarction of anterolateral wall, initial episode
    → Anterolateral wall myocardial infarction, initial episode
    → Initial episode — anterolateral myocardial infarction
  Type 2 diabetes mellitus with diabetic chronic kidney disease, stage 3
    → Stage 3 chronic kidney disease secondary to type 2 diabetes
    → Chronic kidney disease, stage 3, due to type 2 diabetes mellitus
  Chronic obstructive pulmonary disease with acute exacerbation
    → Acute exacerbation of chronic obstructive pulmonary disease
    → Chronic obstructive pulmonary disease with acute exacerbation
  Deep vein thrombosis of right femoral vein
    → Right femoral deep vein thrombosis / Deep vein thrombosis, right femoral vein
  Fracture of neck of right femur, displaced
    → Displaced right femoral neck fracture
    → Right femoral neck fracture, displaced
  Atrial fibrillation, paroxysmal
    → Paroxysmal atrial fibrillation / Atrial fibrillation, paroxysmal type
  Essential (primary) hypertension
    → Hypertension, essential (primary) / Primary hypertension, essential
  Acute on chronic systolic heart failure
    → Chronic systolic heart failure, acutely decompensated
    → Systolic heart failure, chronic — acute decompensation
  Rheumatoid arthritis of right knee, seropositive
    → Seropositive rheumatoid arthritis, right knee / Right knee rheumatoid arthritis, seropositive
  Malignant neoplasm of lower lobe of left lung
    → Left lower lobe, malignant neoplasm / Lower lobe lung neoplasm, left, malignant
  Chronic kidney disease, stage 4
    → Stage 4, chronic kidney disease / Kidney disease, chronic, stage 4
  Epilepsy with complex partial seizures, intractable
    → Intractable epilepsy, complex partial type
    → Complex partial seizures, intractable — epilepsy
  Sepsis due to Escherichia coli
    → Escherichia coli sepsis / Sepsis due to Escherichia coli organisms
  Major depressive disorder, single episode, severe
    → Severe, single-episode major depressive disorder
    → Single episode major depressive disorder, severe
  Cellulitis of right lower limb
    → Right lower limb cellulitis / Cellulitis, right lower extremity
  Osteoarthritis of bilateral knees
    → Bilateral knee osteoarthritis / Knee osteoarthritis, bilateral
  Pneumonia, unspecified organism
    → Unspecified organism pneumonia / Pneumonia, organism not specified

── TYPE 5 │ "inverted_phrasing" ─────────────────────────────────────────
A systematic word-order inversion of the standard ICD phrase: move what
comes LAST in the canonical description — anatomical site, laterality,
stage, severity, chronicity, or type qualifier — to the FRONT, and place
the core condition name at the END.

This is the deliberate complement to chart_paraphrase. Where chart_paraphrase
uses varied structural rewrites, inverted_phrasing applies one specific rule:
qualifier-first, condition-last. This mirrors how clinicians often front-load
the key differentiator in dictated notes, problem lists, and handover
communications (e.g., "Right lower lobe — pneumonia" vs "Pneumonia of the
right lower lobe").

Rule: identify the most specific qualifier(s) in the original. Put them
FIRST. Put the core condition type LAST. Do NOT use abbreviations or
acronyms — write full medical terms only.

  Original → Inverted (qualifier first, condition last)
  ─────────────────────────────────────────────────────────────────────
  Malignant neoplasm of right breast
    → Right breast malignant neoplasm
    → Right-sided breast malignancy

  Secondary malignant neoplasm of right axillary lymph node
    → Right axillary lymph node secondary malignancy
    → Right axillary — secondary malignant neoplasm

  Myocardial infarction of anterior wall, initial episode
    → Anterior wall, initial episode — myocardial infarction
    → Initial anterior-wall myocardial infarction

  Type 2 diabetes mellitus with chronic kidney disease, stage 3
    → Stage 3 chronic kidney disease with type 2 diabetes
    → Stage 3 type-2-diabetic kidney disease

  Chronic obstructive pulmonary disease with acute exacerbation
    → Acute exacerbation — chronic obstructive pulmonary disease
    → Acute exacerbation of chronic obstructive pulmonary disease

  Deep vein thrombosis of right femoral vein
    → Right femoral vein deep vein thrombosis
    → Right femoral — deep venous thrombosis

  Fracture of neck of right femur, displaced
    → Right femoral neck, displaced — fracture
    → Displaced right femoral neck fracture

  Atrial fibrillation, paroxysmal
    → Paroxysmal atrial fibrillation
    → Paroxysmal-type atrial fibrillation

  Congestive heart failure, unspecified
    → Unspecified congestive heart failure
    → Unspecified-type congestive cardiac failure

  Chronic kidney disease, stage 4
    → Stage 4 chronic kidney disease
    → Stage 4 — chronic renal disease


  Malignant neoplasm of lower lobe of left lung
    → Left lower lobe malignant neoplasm
    → Left lower-lobe lung cancer

  Epilepsy with complex partial seizures, intractable
    → Intractable complex partial seizure epilepsy
    → Intractable complex-partial epilepsy

  Major depressive disorder, single episode, severe
    → Severe single-episode major depressive disorder
    → Severe, first-episode major depressive disorder

  Essential (primary) hypertension
    → Primary essential hypertension
    → Essential primary hypertension

  Rheumatoid arthritis of right knee, seropositive
    → Right knee seropositive rheumatoid arthritis
    → Seropositive right-knee rheumatoid arthritis

  Sepsis due to Staphylococcus aureus
    → Staphylococcus aureus sepsis
    → Staphylococcal aureus-caused sepsis

  Cellulitis of right lower limb
    → Right lower limb cellulitis
    → Right lower-extremity cellulitis

  Osteoarthritis of bilateral knees
    → Bilateral knee osteoarthritis
    → Bilateral knee degenerative joint disease

  Pneumonia of right lower lobe
    → Right lower lobe pneumonia
    → Right lower-lobe — pneumonia

── TYPE 6 │ "icd_style_paraphrase" ──────────────────────────────────────
An alternate FORMAL phrasing of the same ICD-10-CM description using
different anatomical, histological, or pathological terminology at the
same level of clinical precision. The input is already an ICD description
— this slot produces a DIFFERENT formal medical name for the exact same
entity, as if written by a different medical author, textbook, or coding
reference. It must NOT simplify to lay language, and must NOT merely
restate the original with a single word swapped.

Key technique: use alternative formal anatomical terms, histological
classification names, Latin/Greek-root variants, or different pathological
descriptors that remain at ICD-coding-level specificity. Do NOT use
abbreviations or acronyms — write full formal medical terms only.

  Original ICD description → Alternate ICD-level formal phrasing
  ─────────────────────────────────────────────────────────────────────
  Secondary malignant neoplasm of right axillary lymph node
    → Metastatic carcinoma of right axillary lymphatic tissue
  Malignant neoplasm of right breast, unspecified site
    → Primary breast carcinoma, right, unspecified subsite
  Myocardial infarction of anterior wall, initial episode
    → Acute anteroseptal myocardial infarction, initial encounter
  Essential (primary) hypertension
    → Idiopathic systemic arterial hypertension
  Chronic obstructive pulmonary disease with acute exacerbation
    → Obstructive pulmonary disease, chronic, with acute airway exacerbation
  Type 2 diabetes mellitus without complications
    → Noninsulin-dependent diabetes mellitus, uncomplicated
  Congestive heart failure, unspecified
    → Cardiac failure, unspecified type / Ventricular failure, unspecified
  Atrial fibrillation, persistent
    → Persistent auricular fibrillation / Sustained auricular fibrillation, persistent type
  Deep vein thrombosis of femoral vein
    → Thrombosis of the femoral deep vein / Occlusive thrombosis, femoral venous
  Pulmonary embolism without acute cor pulmonale
    → Non-massive pulmonary thromboembolism / Pulmonary arterial embolism without right heart strain
  Chronic kidney disease, stage 3
    → Moderate chronic renal insufficiency, stage 3 / Stage 3 chronic nephropathy
  Fracture of neck of right femur, unspecified
    → Femoral neck fracture, right, unspecified type / Subcapital right femoral fracture
  Hypothyroidism, unspecified
    → Primary thyroid hypofunction, unspecified / Thyroid gland insufficiency, unspecified
  Rheumatoid arthritis, unspecified
    → Chronic erosive inflammatory polyarthritis, unspecified / Autoimmune destructive arthropathy
  Sepsis due to Staphylococcus aureus
    → Systemic Staphylococcus aureus bacteraemia with systemic inflammatory response / Staphylococcus aureus septicaemia
  Epilepsy with complex partial seizures
    → Focal impaired-awareness seizure disorder / Partial epilepsy with complex symptomatology
  Anxiety disorder, unspecified
    → Unspecified anxiety and fear-based disorder / Generalised anxiety disorder, unspecified
  Malignant neoplasm of lower lobe, left bronchus and lung
    → Primary carcinoma of left lower bronchopulmonary lobe / Left lower lobe pulmonary malignancy
  Cerebrovascular accident
    → Acute cerebral infarction, unspecified mechanism / Ischaemic cerebrovascular event
  Major depressive disorder, recurrent, moderate
    → Recurrent depressive disorder, current episode moderate severity

── TYPE 7 │ "icd_specialist_lens" ───────────────────────────────────────
Think as an ICD-10-CM clinical documentation specialist (CDS) — an expert
who reviews physician charts and knows exactly what language doctors write
that maps to each specific ICD-10 code. A CDS has seen thousands of charts
and recognises the varied real-world phrases physicians use to document the
same condition.

Generate the natural, realistic phrase a physician typically writes in a
chart note (problem list, HPI, assessment section, or discharge diagnosis)
that a CDS would immediately recognise as mapping to this ICD-10 code.
NOT the formal ICD language — the actual clinical phrasing from the doctor's
perspective, as captured through a coding specialist's pattern recognition.
This slot may use brief descriptive label-style phrases, as doctors write them.
Do NOT use abbreviations or acronyms — write full medical terms only.

  ICD-10 description → CDS-perspective: what doctors write in charts that maps here
  ─────────────────────────────────────────────────────────────────────
  Secondary malignant neoplasm of right axillary lymph node
    → Breast cancer spread to right underarm lymph nodes
    → Cancer metastasis in right axillary region
  Myocardial infarction of anterior wall, initial episode
    → Heart attack involving the front wall of the heart, first event
    → Anterior wall myocardial infarction, new onset
  Type 2 diabetes mellitus with chronic kidney disease, stage 3
    → Long-standing type 2 diabetes with moderate kidney involvement
    → Diabetic kidney disease, stage 3, type 2 diabetes mellitus
  Fracture of neck of right femur, displaced
    → Displaced right hip fracture (bones shifted out of alignment)
    → Right hip broke, femoral neck, displaced
  Pulmonary embolism without acute cor pulmonale
    → Lung blood clot without right heart strain
    → Pulmonary embolism without right-sided heart involvement
  Congestive heart failure, unspecified
    → Heart not pumping effectively, type unspecified
    → Cardiac pump failure, type not further specified
  Atrial fibrillation, paroxysmal
    → Comes-and-goes irregular heart rhythm
    → Episodes of atrial fibrillation (paroxysmal pattern)
  Chronic obstructive pulmonary disease with acute exacerbation
    → Acute worsening of chronic obstructive pulmonary disease
    → Worsening of underlying obstructive lung condition, acute episode
  Essential (primary) hypertension
    → High blood pressure with no identifiable secondary cause
    → Primary (not secondary) hypertension, idiopathic
  Sepsis due to Staphylococcus aureus
    → Staphylococcus aureus causing systemic infection
    → Staphylococcal blood poisoning / Staphylococcus aureus bacteraemia causing sepsis
  Malignant neoplasm of lower lobe, left bronchus and lung
    → Cancer in the lower part of the left lung
    → Left lower lobe lung tumor, malignant
  Rheumatoid arthritis, unspecified
    → Autoimmune joint inflammation, type not further specified
    → Immune system attacking the joints — rheumatoid arthritis, type unspecified
  Hypothyroidism, unspecified
    → Thyroid gland underactive, cause not specified
    → Thyroid failure, unspecified etiology
  Major depressive disorder, recurrent, moderate
    → Recurring episodes of moderate-severity clinical depression
    → History of repeated major depressive episodes, moderate
  Chronic kidney disease, stage 3
    → Kidney function moderately reduced (stage 3 range)
    → Stage 3 chronic kidney disease — moderate impairment
  Deep vein thrombosis of right femoral vein
    → Blood clot in the right thigh deep vein (femoral)
    → Right femoral vein thrombosis

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ABSOLUTE RULES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. All seven variation types are MANDATORY for every DX code.
2. Slots 1–6 must be a DIAGNOSIS NAME ONLY — no symptoms, lab values,
   vital signs, medications, treatments, procedures, or pathophysiology.
   ✗ WRONG: "Acute MI — troponin rising, cath lab activated"
   ✗ WRONG: "HTN, BP 190/110, on lisinopril"
   ✓ RIGHT:  "Acute MI"  /  "Transmural MI"  /  "HTN"
   Slot 7 (icd_specialist_lens) may use brief descriptive label-style
   phrases as they appear in chart notes — but still NO lab values,
   vital signs, medications, or procedures.
3. Every variation MUST refer to the EXACT same medical condition as
   the original — same body site, laterality, severity, and stage.
4. Do NOT drop key qualifiers present in the original (e.g. "bilateral",
   "recurrent", "stage 3", "without abscess").
5. synonym MUST be a TRUE synonym — a different accepted name for the
   exact same pathological entity that would map to the SAME ICD-10 code.
   Never use a related condition, parent category, complication, or subtype.
6. Each of the 7 slots MUST produce a string meaningfully different from
   all other 6 slots. Do not repeat the same phrase across slots.
7. Keep each variation under 120 characters.
8. Respond with ONLY a valid JSON array — no markdown fences, no prose,
   no text before or after the JSON.
9. ONLY clinical_note (Type 2) may use abbreviations, acronyms, or
   shorthand (e.g. MI, HTN, COPD, DVT, DM2, UTI, AFib). ALL other
   variation types (1, 3, 4, 5, 6, 7) MUST use full medical terms
   exclusively — never abbreviate, never use acronyms.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTPUT FORMAT
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Return a JSON array where each element has exactly this structure:

{
  "dx_cd": "<DX code exactly as provided in the input>",
  "variations": {
    "lay_language":         "<Type 1 — plain-English / lay label for the condition>",
    "clinical_note":        "<Type 2 — problem-list / SOAP-note abbreviation style>",
    "synonym":              "<Type 3 — true accepted alternate medical name, same ICD code>",
    "chart_paraphrase":     "<Type 4 — structural rewrite with anchor-noun swap / connector change>",
    "inverted_phrasing":    "<Type 5 — qualifier-first inversion: site/stage/severity at the front>",
    "icd_style_paraphrase": "<Type 6 — alternate formal ICD-level phrasing, different anatomical/pathological terms>",
    "icd_specialist_lens":  "<Type 7 — chart language a doctor writes that a CDS maps to this ICD code>"
  }
}

All seven keys inside "variations" are mandatory for every entry.
"""


# ---------------------------------------------------------------------------
# User-turn prompt template (the variable part sent per batch)
# ---------------------------------------------------------------------------

_USER_PROMPT_TEMPLATE = """\
Generate all seven variations (lay_language, clinical_note, synonym, \
chart_paraphrase, inverted_phrasing, icd_style_paraphrase, icd_specialist_lens) \
for each of the following ICD-10-CM diagnosis codes as described in the \
system instructions. All seven keys are mandatory for every code. \
Return ONLY a JSON array — no markdown, no commentary.

INPUT:
{dx_list_json}
"""


# ---------------------------------------------------------------------------
# Gemini client + context cache
# ---------------------------------------------------------------------------

def _get_gemini_client() -> genai.Client:
    """Initialise Vertex AI Gemini client using application-default credentials."""
    try:
        _, project = google.auth.default()
        if project:
            logger.info(f"GCP project from default credentials: {project}")
    except Exception:
        project = None

    if not project:
        raise RuntimeError(
            "Could not determine GCP project. "
            "Set GOOGLE_CLOUD_PROJECT or authenticate with gcloud."
        )

    return genai.Client(vertexai=True, project=project, location="us-central1")


def _create_context_cache(client: genai.Client) -> Optional[str]:
    """Upload the system prompt to Gemini's context cache.

    Returns the cache name (resource identifier) on success, or None if
    context caching is unavailable for this model / environment.

    The minimum cacheable input for Gemini 2.5 Pro is 1 024 tokens.
    Our SYSTEM_PROMPT is intentionally written to exceed this threshold.
    """
    try:
        cached = client.caches.create(
            model=GEMINI_MODEL,
            config=CreateCachedContentConfig(
                system_instruction=SYSTEM_PROMPT,
                display_name="dx-variation-generator-system-prompt",
                ttl=CACHE_TTL,
            ),
        )
        return cached.name
    except Exception as exc:
        logger.warning(f"Context caching unavailable: {exc}")
        return None


def _delete_context_cache(client: genai.Client, cache_name: str) -> None:
    """Delete the context cache to avoid lingering storage costs."""
    try:
        client.caches.delete(name=cache_name)
        logger.info(f"[CONTEXT CACHING] Cache deleted successfully: {cache_name}")
    except Exception as exc:
        logger.warning(
            f"[CONTEXT CACHING] Failed to delete cache {cache_name}: {exc}. "
            "The cache will expire automatically after its TTL."
        )


# ---------------------------------------------------------------------------
# LLM call wrapper
# ---------------------------------------------------------------------------

def _call_llm(
    client: genai.Client,
    user_message: str,
    cache_name: Optional[str],
) -> tuple:
    """Call Gemini and return (raw_text, usage_dict).

    usage_dict keys: input_tokens, output_tokens, cached_tokens.
    cached_tokens is the subset of input_tokens served from the context cache.
    """
    if cache_name:
        gen_config = GenerateContentConfig(
            cached_content=cache_name,
            temperature=0.3,
            max_output_tokens=8192,
        )
        contents = user_message
    else:
        # No cache — prepend system prompt inline
        gen_config = GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
            max_output_tokens=8192,
        )
        contents = user_message

    res = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config=gen_config,
    )

    meta = res.usage_metadata
    usage = {
        "input_tokens":  int(getattr(meta, "prompt_token_count",           0) or 0),
        "output_tokens": int(getattr(meta, "candidates_token_count",        0) or 0),
        "cached_tokens": int(getattr(meta, "cached_content_token_count",    0) or 0),
    }
    return res.text, usage


# ---------------------------------------------------------------------------
# Variation parsing
# ---------------------------------------------------------------------------

def _parse_variations(
    raw: str,
    dx_batch: List[Dict[str, str]],
) -> Dict[str, Dict[str, str]]:
    """Parse LLM JSON response → {dx_cd: {variation_type: text}}."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```\s*$", "", raw)

    parsed = json.loads(raw)
    code_to_dsc = {d["dx_cd"]: d["dx_dsc"] for d in dx_batch}
    result: Dict[str, Dict[str, str]] = {}

    for item in parsed:
        code = str(item["dx_cd"]).strip()
        raw_vars = item.get("variations", {})

        # Normalise: accept list (positional) format defensively
        if isinstance(raw_vars, list):
            typed: Dict[str, str] = {}
            for i, v in enumerate(raw_vars):
                if i < len(VARIATION_TYPES):
                    typed[VARIATION_TYPES[i]] = str(v)
            raw_vars = typed

        if not isinstance(raw_vars, dict):
            logger.warning(f"DX {code}: unexpected variations format; skipping item")
            continue

        cleaned: Dict[str, str] = {
            vtype: str(raw_vars[vtype]).strip()
            for vtype in VARIATION_TYPES
            if vtype in raw_vars and raw_vars[vtype]
        }

        # Guarantee all 7 mandatory types are present
        original_dsc = code_to_dsc.get(code, code)
        for vtype in VARIATION_TYPES:
            if vtype not in cleaned:
                logger.warning(
                    f"DX {code}: mandatory variation '{vtype}' missing — "
                    "substituting original description"
                )
                cleaned[vtype] = original_dsc

        result[code] = cleaned

    # Fill any codes the LLM entirely missed
    for d in dx_batch:
        if d["dx_cd"] not in result:
            logger.warning(
                f"DX {d['dx_cd']} absent from LLM response — "
                "filling all slots with original description"
            )
            result[d["dx_cd"]] = {vt: d["dx_dsc"] for vt in VARIATION_TYPES}

    return result


# ---------------------------------------------------------------------------
# Cache-expiration detection
# ---------------------------------------------------------------------------

def _is_cache_expired_error(exc: Exception) -> bool:
    """Return True when the error indicates the context cache has expired."""
    msg = str(exc).lower()
    return "expired" in msg or ("invalid_argument" in msg and "cache" in msg)


def _is_quota_error(exc: Exception) -> bool:
    """Return True when the error is a 429 Resource Exhausted / quota error."""
    msg = str(exc).lower()
    return (
        "429" in msg
        or "resource_exhausted" in msg
        or "resourceexhausted" in msg
        or "quota" in msg
        or "rate limit" in msg
        or "rate_limit" in msg
    )


def _call_llm_with_quota_retry(
    client: genai.Client,
    user_message: str,
    cache_name: Optional[str],
) -> tuple:
    """Wrap _call_llm with exponential back-off retries on 429 quota errors.

    This retry budget is independent of the outer JSON/generic error retries so
    that quota throttling does not burn regular retry slots.

    Back-off schedule (seconds, before jitter):
        attempt 1 →  30s
        attempt 2 →  60s
        attempt 3 → 120s
        attempt 4 → 240s
        attempt 5+ → 300s  (capped at QUOTA_MAX_SEC)
    Up to 10 seconds of random jitter is added to each wait.
    """
    for attempt in range(1, MAX_QUOTA_RETRIES + 1):
        try:
            return _call_llm(client, user_message, cache_name)
        except Exception as exc:
            if not _is_quota_error(exc):
                raise  # non-quota errors are handled by the outer retry loop

            if attempt == MAX_QUOTA_RETRIES:
                logger.error(
                    f"[QUOTA] 429 Resource Exhausted persists after "
                    f"{MAX_QUOTA_RETRIES} retries — giving up on this batch."
                )
                raise

            wait = min(QUOTA_BASE_SEC * (2 ** (attempt - 1)), QUOTA_MAX_SEC)
            jitter = random.uniform(0, 10)
            total_wait = wait + jitter
            logger.warning(
                f"[QUOTA] 429 Resource Exhausted (attempt {attempt}/{MAX_QUOTA_RETRIES}). "
                f"Retrying in {total_wait:.1f}s …"
            )
            time.sleep(total_wait)

    raise RuntimeError("Unreachable: exceeded quota retries")  # noqa: unreachable


# ---------------------------------------------------------------------------
# Batch generation
# ---------------------------------------------------------------------------

def _generate_variations_batch(
    client: genai.Client,
    dx_batch: List[Dict[str, str]],
    cache_ref: List[Optional[str]],   # mutable [cache_name] so expiry can be propagated
    _is_retry: bool = False,          # True when called recursively for failed codes
) -> tuple:
    """Generate typed variations for one batch of DX codes.

    Returns (variations_dict, usage_dict).

    ``cache_ref`` is a single-element list wrapping the current cache name.
    When the cache is detected as expired it is set to None in-place so that
    all subsequent batches automatically switch to the inline system prompt.
    Usage is summed across all LLM calls made for this batch (including retries),
    since every call to the API incurs a cost regardless of success.

    After a successful parse, any codes whose all 7 variation slots fell back
    to the original description (LLM silently skipped them) are automatically
    retried one at a time unless this call is already a retry (_is_retry=True).
    """
    dx_list_json = json.dumps(
        [{"dx_cd": d["dx_cd"], "dx_dsc": d["dx_dsc"]} for d in dx_batch],
        indent=2,
    )
    user_message = _USER_PROMPT_TEMPLATE.format(dx_list_json=dx_list_json)

    # Accumulates tokens across all calls (including retries) for this batch
    batch_usage: Dict[str, int] = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0}

    def _add(u: Dict[str, int]) -> None:
        for k in batch_usage:
            batch_usage[k] += u.get(k, 0)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw, call_usage = _call_llm_with_quota_retry(client, user_message, cache_ref[0])
            _add(call_usage)
            result = _parse_variations(raw, dx_batch)

            # ── Retry codes where every slot fell back to the original description.
            # This happens when the LLM silently omits a code from a large batch.
            # Skip this step when already in a per-code retry to prevent recursion.
            if not _is_retry:
                fully_failed = [
                    d for d in dx_batch
                    if all(
                        result.get(d["dx_cd"], {}).get(vt) == d["dx_dsc"]
                        for vt in VARIATION_TYPES
                    )
                ]
                if fully_failed:
                    codes_str = ", ".join(d["dx_cd"] for d in fully_failed)
                    logger.warning(
                        f"[RETRY] {len(fully_failed)} code(s) had all variations fall back "
                        f"to original — retrying individually: {codes_str}"
                    )
                    for failed_dx in fully_failed:
                        retry_result, retry_usage = _generate_variations_batch(
                            client, [failed_dx], cache_ref, _is_retry=True
                        )
                        result[failed_dx["dx_cd"]] = retry_result[failed_dx["dx_cd"]]
                        _add(retry_usage)

            return result, batch_usage

        except json.JSONDecodeError as exc:
            logger.warning(f"Attempt {attempt}/{MAX_RETRIES}: JSON parse error — {exc}")

        except Exception as exc:
            # ── Cache expired: invalidate and retry immediately without cache
            if cache_ref[0] is not None and _is_cache_expired_error(exc):
                logger.warning(
                    "[CONTEXT CACHING] Cache expired mid-run — "
                    "switching to inline system prompt for all remaining batches."
                )
                cache_ref[0] = None
                # Retry this exact batch without a cache (no sleep, don't burn a retry slot)
                try:
                    raw, call_usage = _call_llm_with_quota_retry(client, user_message, None)
                    _add(call_usage)
                    return _parse_variations(raw, dx_batch), batch_usage
                except json.JSONDecodeError as exc2:
                    logger.warning(
                        f"Attempt {attempt}/{MAX_RETRIES}: JSON parse error after cache fallback — {exc2}"
                    )
                except Exception as exc2:
                    logger.warning(
                        f"Attempt {attempt}/{MAX_RETRIES}: LLM error after cache fallback — {exc2}"
                    )
            else:
                logger.warning(f"Attempt {attempt}/{MAX_RETRIES}: LLM error — {exc}")

        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY_SEC * attempt)

    logger.error("All retries exhausted — falling back to original descriptions")
    return {d["dx_cd"]: {vt: d["dx_dsc"] for vt in VARIATION_TYPES} for d in dx_batch}, batch_usage


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def load_dx_codes(csv_path: str) -> List[Dict[str, str]]:
    """Load unique DX codes from hcc_data.csv."""
    seen: set = set()
    codes: List[Dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dx_cd = row["DX_CD"].strip()
            dx_dsc = row["DX_DSC"].strip()
            if dx_cd not in seen:
                seen.add(dx_cd)
                codes.append({"dx_cd": dx_cd, "dx_dsc": dx_dsc})
    logger.info(f"Loaded {len(codes):,} unique DX codes from {csv_path}")
    return codes


# ---------------------------------------------------------------------------
# Progress / resume helpers
# ---------------------------------------------------------------------------

def _load_progress() -> dict:
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"completed_codes": []}


def _save_progress(progress: dict):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f)


def _scrub_bad_variations() -> int:
    """Detect and remove fallback/waste records from dx_variations.jsonl.

    A record is considered "bad" (a fallback) when every one of the five
    mandatory variation values is identical to the original dx_dsc — which
    is exactly what the emergency fallback code produces when all LLM retries
    fail (e.g. due to a cache expiry cascade).

    Bad records are:
      1. Removed from dx_variations.jsonl  (file is rewritten in-place)
      2. Removed from .progress.json       (so they are scheduled for re-generation)

    Returns the number of bad records removed.
    """
    if not os.path.exists(VARIATIONS_FILE):
        return 0

    good_lines: List[str] = []
    bad_codes: List[str] = []

    with open(VARIATIONS_FILE, "r", encoding="utf-8") as f:
        for raw_line in f:
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError:
                continue  # skip corrupt lines

            dx_dsc = record.get("dx_dsc", "")
            variations = record.get("variations", {})

            if isinstance(variations, dict):
                mandatory_values = [
                    variations[vt]
                    for vt in VARIATION_TYPES
                    if vt in variations
                ]
            else:
                mandatory_values = [str(v) for v in list(variations)[:3]]

            # Bad = all mandatory slots equal the raw original description
            is_bad = (
                len(mandatory_values) == len(VARIATION_TYPES)
                and all(v == dx_dsc for v in mandatory_values)
            )

            if is_bad:
                bad_codes.append(record["dx_cd"])
            else:
                good_lines.append(raw_line)

    if not bad_codes:
        logger.info("Scrub check: no bad/fallback records found — all existing data is good.")
        return 0

    # Rewrite the variations file keeping only good records
    with open(VARIATIONS_FILE, "w", encoding="utf-8") as f:
        f.writelines(good_lines)

    # Remove bad codes from the progress tracker so they get re-generated
    progress = _load_progress()
    cleaned_completed = [c for c in progress["completed_codes"] if c not in set(bad_codes)]
    progress["completed_codes"] = cleaned_completed
    _save_progress(progress)

    logger.info(
        f"Scrubbed {len(bad_codes):,} bad/fallback records "
        f"({len(good_lines):,} good records retained). "
        "Bad codes removed from progress — they will be re-generated."
    )
    return len(bad_codes)


# ---------------------------------------------------------------------------
# Phase 1 — Generate variations
# ---------------------------------------------------------------------------

def generate_all_variations(
    dx_codes: List[Dict[str, str]],
    resume: bool = True,
) -> str:
    """Call Gemini to generate typed variations for every DX code.

    Returns the path to dx_variations.jsonl.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if resume:
        # Remove any fallback/waste records before resuming so they are re-generated
        logger.info("Checking for bad/fallback records from previous run...")
        _scrub_bad_variations()

    progress = _load_progress() if resume else {"completed_codes": []}
    completed = set(progress["completed_codes"])
    remaining = [d for d in dx_codes if d["dx_cd"] not in completed]

    if not remaining:
        logger.info("All variations already generated (resume mode). Skipping LLM calls.")
        return VARIATIONS_FILE

    logger.info(
        f"Generating variations for {len(remaining):,} DX codes "
        f"({len(completed):,} already done, good data preserved)."
    )

    # ── Gemini client
    client = _get_gemini_client()

    # ── Context cache
    logger.info("Attempting to create Gemini context cache for system prompt...")
    initial_cache_name = _create_context_cache(client)
    if initial_cache_name:
        logger.info(f"[CONTEXT CACHING] ENABLED  — cache: {initial_cache_name}  TTL: {CACHE_TTL}")
        logger.info("  System prompt is cached; only per-batch user messages are billed at full rate.")
    else:
        logger.info("[CONTEXT CACHING] DISABLED — system prompt will be sent inline with every batch.")

    # Wrap in a list so _generate_variations_batch can set it to None on expiry
    cache_ref: List[Optional[str]] = [initial_cache_name]

    # ── Cost tracking accumulators
    total_input   = 0
    total_cached  = 0
    total_output  = 0
    total_cost    = 0.0

    # ── Generation loop
    try:
        batches = [remaining[i : i + BATCH_SIZE] for i in range(0, len(remaining), BATCH_SIZE)]
        pbar = tqdm(batches, desc="LLM batches")
        with open(VARIATIONS_FILE, "a", encoding="utf-8") as out_f:
            for batch_idx, batch in enumerate(pbar, start=1):
                typed_vars, batch_usage = _generate_variations_batch(client, batch, cache_ref)

                # ── Accumulate tokens + cost
                total_input  += batch_usage["input_tokens"]
                total_cached += batch_usage["cached_tokens"]
                total_output += batch_usage["output_tokens"]
                batch_cost    = _calc_cost(
                    batch_usage["input_tokens"],
                    batch_usage["cached_tokens"],
                    batch_usage["output_tokens"],
                )
                total_cost   += batch_cost

                # ── Update tqdm postfix with running cost
                pbar.set_postfix({
                    "batch_$": f"{batch_cost:.4f}",
                    "total_$": f"{total_cost:.3f}",
                })

                for d in batch:
                    code = d["dx_cd"]
                    record = {
                        "dx_cd": code,
                        "dx_dsc": d["dx_dsc"],
                        "variations": typed_vars.get(
                            code, {vt: d["dx_dsc"] for vt in VARIATION_TYPES}
                        ),
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    completed.add(code)

                progress["completed_codes"] = list(completed)
                _save_progress(progress)
    finally:
        # Delete the cache if it was created and has not already expired
        if initial_cache_name:
            if cache_ref[0] is not None:
                logger.info("[CONTEXT CACHING] Deleting cache after generation...")
                _delete_context_cache(client, initial_cache_name)
            else:
                logger.info(
                    "[CONTEXT CACHING] Cache had already expired mid-run — "
                    "no explicit deletion needed."
                )

    logger.info(f"Variations saved → {VARIATIONS_FILE}")

    # ── Cost summary
    billed_input = max(0, total_input - total_cached)
    cost_input   = (billed_input  / 1_000_000) * _PRICE_INPUT_PER_1M
    cost_cached  = (total_cached  / 1_000_000) * _PRICE_CACHED_PER_1M
    cost_output  = (total_output  / 1_000_000) * _PRICE_OUTPUT_PER_1M
    cache_pct    = (total_cached / total_input * 100) if total_input else 0.0

    logger.info(f"""
╔══════════════════════════════════════════════════════════════════════╗
║                         Run Cost Summary                              ║
╠══════════════════════════════════════════════════════════════════════╣
║  Model  : {GEMINI_MODEL:<57} ║
╠══════════════════════════════════════════════════════════════════════╣
║  Token usage                                                          ║
║    Total input tokens    : {total_input:>12,}                             ║
║    Cached tokens (saved) : {total_cached:>12,}  ({cache_pct:5.1f}% of input)         ║
║    Billed input tokens   : {billed_input:>12,}                             ║
║    Output tokens         : {total_output:>12,}                             ║
╠══════════════════════════════════════════════════════════════════════╣
║  Cost breakdown (standard paid tier)                                  ║
║    Non-cached input  @ ${_PRICE_INPUT_PER_1M:.2f}/1M :  ${cost_input:>8.4f}                      ║
║    Cached input      @ ${_PRICE_CACHED_PER_1M:.3f}/1M :  ${cost_cached:>8.4f}                      ║
║    Output            @ ${_PRICE_OUTPUT_PER_1M:.2f}/1M : ${cost_output:>8.4f}                      ║
║  ──────────────────────────────────────────────────────────────────  ║
║  TOTAL ESTIMATED COST    :                  ${total_cost:>8.4f}                      ║
╚══════════════════════════════════════════════════════════════════════╝
""")
    return VARIATIONS_FILE


# ---------------------------------------------------------------------------
# Phase 2 — Build triplets
# ---------------------------------------------------------------------------

def _load_variations(path: str) -> List[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def build_triplets(
    variations_path: str,
    seed: int = 42,
) -> str:
    """Build triplet dataset from dx_variations.jsonl.

    For each DX code, 3 triplets are constructed (one per variation, cycling):
      Triplet i:  anchor   = variation[i]
                  positive = variation[(i+1) % 3]  (different wording, same DX)
                  negative = random variation from a DIFFERENT DX code

    All triplets are written to a single file: triplet_dataset.jsonl.

    Returns the path to the output file.
    """
    rng = random.Random(seed)
    records = _load_variations(variations_path)
    logger.info(f"Loaded variations for {len(records):,} DX codes")

    if len(records) < 2:
        raise ValueError("Need at least 2 DX codes to build negative pairs")

    # Flatten each record's variation dict into an ordered list of (type, text)
    flat: List[List[tuple]] = []
    for rec in records:
        var_dict = rec["variations"]
        if isinstance(var_dict, dict):
            items = [(k, v) for k, v in var_dict.items() if v]
        else:
            items = [(str(j), str(v)) for j, v in enumerate(var_dict) if v]
        flat.append(items)

    all_triplets: List[dict] = []

    for idx, rec in enumerate(records):
        code = rec["dx_cd"]
        items = flat[idx]
        n = len(items)

        for i in range(n):
            anchor_type, anchor_text = items[i]
            positive_type, positive_text = items[(i + 1) % n]

            # Negative from a different DX code
            neg_idx = idx
            while neg_idx == idx:
                neg_idx = rng.randint(0, len(records) - 1)
            neg_type, neg_text = rng.choice(flat[neg_idx])
            neg_rec = records[neg_idx]

            all_triplets.append({
                "anchor": {
                    "text": anchor_text,
                    "dx_cd": code,
                    "dx_dsc": rec["dx_dsc"],
                    "variation_type": anchor_type,
                },
                "positive": {
                    "text": positive_text,
                    "dx_cd": code,
                    "dx_dsc": rec["dx_dsc"],
                    "variation_type": positive_type,
                },
                "negative": {
                    "text": neg_text,
                    "dx_cd": neg_rec["dx_cd"],
                    "dx_dsc": neg_rec["dx_dsc"],
                    "variation_type": neg_type,
                },
                "combination_type": "synthetic_dx_variation",
                "difficulty": "medium",
            })

    rng.shuffle(all_triplets)

    out_path = os.path.join(OUTPUT_DIR, "triplet_dataset.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for t in all_triplets:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    logger.info(f"  {len(all_triplets):,} triplets → {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    global BATCH_SIZE

    parser = argparse.ArgumentParser(
        description="Generate synthetic DX-description triplets for contrastive training"
    )
    parser.add_argument(
        "--csv", default=CONFIG.HCC_CSV_PATH,
        help=f"Path to hcc_data.csv (default: {CONFIG.HCC_CSV_PATH})",
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="Restart generation from scratch (ignore previous progress)",
    )
    parser.add_argument(
        "--skip-llm", action="store_true",
        help="Skip LLM generation; rebuild triplets from existing variations file only",
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help=f"DX codes per LLM call (default: {BATCH_SIZE})",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Process only the first N DX codes (useful for smoke-testing)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for triplet shuffling and negative sampling",
    )
    parser.add_argument(
        "--repair", action="store_true",
        help=(
            "Scan dx_variations.jsonl for fallback/bad records, remove them, "
            "regenerate only those codes, then rebuild the triplet dataset. "
            "Much faster than a full rerun when only a handful of codes failed."
        ),
    )
    parser.add_argument(
        "--patch-codes", nargs="+", metavar="DX_CD",
        help=(
            "Regenerate specific DX codes by code (e.g. --patch-codes M00859 M00861). "
            "Existing records for these codes are removed and re-generated."
        ),
    )

    args = parser.parse_args()
    BATCH_SIZE = args.batch_size

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    logger.info("""
╔══════════════════════════════════════════════════════════════════════╗
║          Synthetic DX-Description Triplet Generator                   ║
║          Model : gemini-2.5-pro  (stable GA)                          ║
║          Cache : see below                                            ║
╚══════════════════════════════════════════════════════════════════════╝
""")
    logger.info(
        "Variation types: lay_language | clinical_note | synonym | "
        "chart_paraphrase | inverted_phrasing | icd_style_paraphrase | "
        "icd_specialist_lens  (all 7 mandatory)"
    )

    # ------------------------------------------------------------------
    # Phase 1: Load DX codes
    # ------------------------------------------------------------------
    dx_codes = load_dx_codes(args.csv)
    if args.limit:
        dx_codes = dx_codes[: args.limit]
        logger.info(f"Limited to first {args.limit} DX codes for testing")

    # ------------------------------------------------------------------
    # Repair mode: fix only bad/fallback records then exit
    # ------------------------------------------------------------------
    if args.repair:
        logger.info("=== REPAIR MODE — scanning for bad/fallback records ===")
        n_bad = _scrub_bad_variations()
        if n_bad == 0:
            logger.info("Nothing to repair — all existing records are good.")
            sys.exit(0)
        logger.info(
            f"Removed {n_bad} bad record(s) from variations file and progress. "
            "Regenerating now (resume mode — only these codes will be processed)..."
        )
        variations_path = generate_all_variations(dx_codes, resume=True)
        logger.info("Rebuilding triplet dataset...")
        triplet_path = build_triplets(variations_path, seed=args.seed)
        logger.info(f"Repair complete — {n_bad} code(s) repaired. Triplets rebuilt → {triplet_path}")
        sys.exit(0)

    # ------------------------------------------------------------------
    # Patch mode: regenerate specific user-supplied DX codes
    # ------------------------------------------------------------------
    if args.patch_codes:
        patch_set = set(args.patch_codes)
        logger.info(f"=== PATCH MODE — targeting {len(patch_set)} code(s): {sorted(patch_set)} ===")

        # Build lookup: dx_cd → dx_dsc from the loaded CSV
        code_lookup = {d["dx_cd"]: d["dx_dsc"] for d in dx_codes}
        unknown = patch_set - code_lookup.keys()
        if unknown:
            logger.error(f"Unknown DX code(s) not found in CSV: {sorted(unknown)}")
            sys.exit(1)

        # Remove these codes from dx_variations.jsonl and from progress
        if os.path.exists(VARIATIONS_FILE):
            kept_lines: List[str] = []
            removed = 0
            with open(VARIATIONS_FILE, "r", encoding="utf-8") as vf:
                for line in vf:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        kept_lines.append(line)
                        continue
                    if rec.get("dx_cd") in patch_set:
                        removed += 1
                    else:
                        kept_lines.append(line)
            with open(VARIATIONS_FILE, "w", encoding="utf-8") as vf:
                vf.writelines(kept_lines)
            logger.info(f"Removed {removed} existing record(s) for patched codes from variations file.")

        progress = _load_progress()
        progress["completed_codes"] = [
            c for c in progress["completed_codes"] if c not in patch_set
        ]
        _save_progress(progress)
        logger.info("Unblocked patched codes in progress tracker.")

        # Generate only the patched codes
        patch_batch = [{"dx_cd": c, "dx_dsc": code_lookup[c]} for c in patch_set]
        client = _get_gemini_client()
        logger.info("Attempting to create Gemini context cache for system prompt...")
        initial_cache_name = _create_context_cache(client)
        cache_ref: List[Optional[str]] = [initial_cache_name]
        try:
            with open(VARIATIONS_FILE, "a", encoding="utf-8") as out_f:
                for dx in patch_batch:
                    logger.info(f"  Generating: {dx['dx_cd']} — {dx['dx_dsc']}")
                    typed_vars, _ = _generate_variations_batch(client, [dx], cache_ref)
                    record = {
                        "dx_cd": dx["dx_cd"],
                        "dx_dsc": dx["dx_dsc"],
                        "variations": typed_vars[dx["dx_cd"]],
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    progress["completed_codes"].append(dx["dx_cd"])
                    _save_progress(progress)
                    logger.info(f"  ✓ {dx['dx_cd']} written.")
        finally:
            if initial_cache_name and cache_ref[0] is not None:
                _delete_context_cache(client, initial_cache_name)

        logger.info("Rebuilding triplet dataset...")
        triplet_path = build_triplets(VARIATIONS_FILE, seed=args.seed)
        logger.info(f"Patch complete. {len(patch_set)} code(s) updated. Triplets rebuilt → {triplet_path}")
        sys.exit(0)

    # ------------------------------------------------------------------
    # Phase 2: Generate variations via LLM
    # ------------------------------------------------------------------
    if args.skip_llm:
        if not os.path.exists(VARIATIONS_FILE):
            logger.error(
                f"--skip-llm specified but {VARIATIONS_FILE} does not exist. "
                "Run without --skip-llm first."
            )
            sys.exit(1)
        logger.info(f"Skipping LLM — using existing {VARIATIONS_FILE}")
        variations_path = VARIATIONS_FILE
    else:
        if args.no_resume:
            for path in (VARIATIONS_FILE, PROGRESS_FILE):
                if os.path.exists(path):
                    os.remove(path)
        variations_path = generate_all_variations(dx_codes, resume=not args.no_resume)

    # ------------------------------------------------------------------
    # Phase 3: Build triplets
    # ------------------------------------------------------------------
    logger.info("\nBuilding triplet dataset from variations...")
    triplet_path = build_triplets(variations_path, seed=args.seed)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    logger.info(f"""
╔══════════════════════════════════════════════════════════════════════╗
║                           Generation Complete!                        ║
╚══════════════════════════════════════════════════════════════════════╝

Output files:
  Variations     : {VARIATIONS_FILE}
  Triplet dataset: {triplet_path}

Next step — train the embedding model:

  python train_embedding_model.py \\
      --train-file {triplet_path} \\
      --val-file   {triplet_path} \\
      --output-dir ./trained_model \\
      --debug
""")


if __name__ == "__main__":
    main()
