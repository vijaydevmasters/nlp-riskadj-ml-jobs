"""
Unified Configuration for AccuRisk AI

Section 1 — HCC Pipeline (solution_v2)
    Controls the embedding model, data source, database connection,
    hybrid search parameters, and LLM settings for the HCC inference pipeline.

Section 2 — Training & Evidence Pipeline
    Settings for triplet generation, evidence window creation, NER dataset
    building, and all fine-tuning related workflows.

Both SOLUTION_V2_CONFIG and CONFIG point to the same instance so that:
    - HCC pipeline code uses:  from config import SOLUTION_V2_CONFIG as CFG
    - Training pipeline code:  from config import CONFIG
"""

import os
import urllib.request
from dataclasses import dataclass, field
from typing import Optional, List, Dict


# ---------------------------------------------------------------------------
# GCP project / environment detection
# ---------------------------------------------------------------------------

def _detect_gcp_project() -> str:
    """
    Resolve the active GCP project ID at startup.

    Resolution order:
      1. GOOGLE_CLOUD_PROJECT or GCLOUD_PROJECT env var — set this locally
         (e.g. ``export GOOGLE_CLOUD_PROJECT=ihg-de-dev``) for local dev runs.
      2. GCP instance metadata server — automatically available on Cloud Run,
         GCE, GKE, and any other GCP-managed runtime at no extra setup.

    Returns an empty string if neither source is available (e.g. fully offline).
    """
    for var in ("GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT"):
        project = os.environ.get(var, "").strip()
        if project:
            return project
    try:
        req = urllib.request.Request(
            "http://metadata.google.internal/computeMetadata/v1/project/project-id",
            headers={"Metadata-Flavor": "Google"},
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            return resp.read().decode().strip()
    except Exception:
        return ""


# Resolved once at import time — safe for module-level field defaults below.
_GCP_PROJECT: str = _detect_gcp_project()

# Derive logical environment: any project containing "ihg-de-test" → test, else → dev.
_GCP_ENV: str = "test" if "ihg-de-test" in _GCP_PROJECT else "dev"

# ---------------------------------------------------------------------------
# GCP Resource Labels (IBX standard tagging policy)
# ---------------------------------------------------------------------------
# These labels are attached to every Vertex AI / Gemini API call so that GCP
# cost reports, budgets, and audit logs can be attributed back to this project.
#
# Most values are fixed for this service; override any of them at runtime via
# the corresponding environment variable (e.g. export IBX_ENVIRONMENT=prod).
# ---------------------------------------------------------------------------

GCP_LABELS: dict = {
    "environment":    os.environ.get("IBX_ENVIRONMENT",    _GCP_ENV),               # dev | test | prod
    "application":    os.environ.get("IBX_APPLICATION",    "nlp-riskadj-ml"),
}

# Per-environment defaults.  Override any value at runtime via the matching env var.
_ENV_DEFAULTS: dict = {
    "dev": {
        "PG_INSTANCE_CONNECTION_NAME": "ihg-de-dev:us-central1:pgsql-de-dev",
        "VERTEX_EMBEDDING_ENDPOINT_ID": "120297567194972160",
        "FINETUNED_EMBEDDING_MODEL_PATH": "gs://ihg-de-dev-hdp/dev/etl/emr/chart/model_data/trained_model_synthetic_v2/merged",
    },
    "test": {
        "PG_INSTANCE_CONNECTION_NAME": "ihg-de-test:us-central1:pgsql-de-test",
        "VERTEX_EMBEDDING_ENDPOINT_ID": "405009506137800704",
        "FINETUNED_EMBEDDING_MODEL_PATH": "gs://ihg-de-test-hdp/test/etl/emr/chart/model_data/trained_model_synthetic/merged",
    },
}


@dataclass
class SolutionV2Config:
    """Unified configuration for both HCC inference and training pipelines."""

    # =====================================================================
    # Section 1 — HCC Pipeline (solution_v2)
    # =====================================================================

    # === EMBEDDING MODEL ===
    EMBEDDING_MODEL: str = "thomas-sounack/BioClinical-ModernBERT-large"
    EMBEDDING_DIM: int = 1024
    EMBEDDING_MAX_LENGTH: int = 512
    EMBEDDING_BATCH_SIZE: int = 64

    # Path to the fine-tuned, fully-merged (LoRA-fused) embedding model.
    # • Local training output  → "./trained_model_synthetic/merged"
    # • GCS / cloud storage    → "gs://your-bucket/models/merged"
    # When a gs:// URI is provided, hcc_code_mapper downloads the files to a
    # local temp directory at startup before calling from_pretrained().
    # NOTE: Only used by load_hcc_records.py for bulk loading. The inference
    # pipeline uses the Vertex AI endpoint below instead.
    # Default is resolved from _ENV_DEFAULTS based on the detected GCP project.
    FINETUNED_EMBEDDING_MODEL_PATH: str = os.environ.get(
        "FINETUNED_EMBEDDING_MODEL_PATH",
        _ENV_DEFAULTS[_GCP_ENV]["FINETUNED_EMBEDDING_MODEL_PATH"],
    )

    # === VERTEX AI EMBEDDING ENDPOINT ===
    # The inference pipeline calls this endpoint for batch embeddings instead
    # of loading the model into memory.  Set via env vars or override here.
    # Default is resolved from _ENV_DEFAULTS based on the detected GCP project.
    VERTEX_EMBEDDING_ENDPOINT_ID: str = os.environ.get(
        "VERTEX_EMBEDDING_ENDPOINT_ID",
        _ENV_DEFAULTS[_GCP_ENV]["VERTEX_EMBEDDING_ENDPOINT_ID"],
    )
    VERTEX_EMBEDDING_REGION: str = os.environ.get("VERTEX_EMBEDDING_REGION", "us-east4")
    VERTEX_EMBEDDING_PROJECT: str = os.environ.get("VERTEX_EMBEDDING_PROJECT", "")

    # === DATA SOURCE ===
    HCC_CSV_PATH: str = "./data/hix_data.csv"

    # === PROJECT IDENTIFIER ===
    PJT_ID: str = "HIX"

    # === CLOUD SQL CONNECTION (via google-cloud-sql-connector + IAM auth) ===
    # Instance connection name: PROJECT:REGION:INSTANCE
    # Default is resolved from _ENV_DEFAULTS based on the detected GCP project.
    PG_INSTANCE_CONNECTION_NAME: str = os.environ.get(
        "PG_INSTANCE_CONNECTION_NAME",
        _ENV_DEFAULTS[_GCP_ENV]["PG_INSTANCE_CONNECTION_NAME"],
    )
    PG_DATABASE: str = os.environ.get("PG_DATABASE", "nlp_riskadj_ml")
    # Leave empty to auto-detect from GCP metadata (e.g. sa-name@project.iam)
    PG_USER: str = os.environ.get("PG_USER", "")
    PG_SCHEMA: str = os.environ.get("PG_SCHEMA", "riskadj")

    # Legacy direct-connection fields (local dev / fallback only)
    # PG_HOST: str = os.environ.get("PG_HOST", "localhost")
    # PG_PORT: int = int(os.environ.get("PG_PORT", "5432"))
    # PG_PASSWORD: str = os.environ.get("PG_PASSWORD", "")

    # === TABLE ===
    TABLE_NAME: str = "HCC_DX_EMBEDDING"

    # === INSERT BEHAVIOUR ===
    DB_BATCH_SIZE: int = 100

    # === SEARCH ===
    SEARCH_TOP_K: int = 8
    HYBRID_RRF_K: int = 60
    RRF_SEMANTIC_WEIGHT: float = 0.7
    RRF_KEYWORD_WEIGHT: float = 0.3

    # Maximum spans per chunk in batch_search().  Each chunk becomes one
    # Vertex AI embedding call + two SQL LATERAL JOIN queries.  Aligned
    # with the GPU_BATCH_SIZE in serve_embeddings.py so one chunk maps to
    # one GPU forward pass.  Safe up to ~500-600 for L4 24 GB with short
    # spans (~50 words).  Lower if you hit SQL timeouts on very large tables.
    SEARCH_CHUNK_SIZE: int = 512

    # === FAMILY EXPANSION ===
    FAMILY_MAX_CODES: int = 5

    # === CONTEXT WINDOW FOR SPAN EXTRACTION ===
    # Number of paragraphs before and after the current paragraph to send as
    # surrounding context to the extraction LLM (Node 3).  Helps the model
    # detect family-history / social-history spans and enrich diagnoses.
    CONTEXT_PARAGRAPHS_N: int = 2

    # === LLM (Gemini via Vertex AI) ===
    GEMINI_MODEL: str = "gemini-2.5-flash-lite"
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_OUTPUT_TOKENS: int = 4000
    COST_PER_1M_INPUT_TOKENS: float = 0.1
    COST_PER_1M_OUTPUT_TOKENS: float = 0.4
    COST_PER_1M_CACHED_TOKENS: float = 0.01

    # === REGIONAL FALLBACK FOR 429 RESOURCE_EXHAUSTED ===
    # Primary region for LLM calls and explicit context caches.
    LLM_PRIMARY_REGION: str = os.environ.get("LLM_PRIMARY_REGION", "us-east4")
    # Secondary region used when primary is quota-exhausted.
    LLM_SECONDARY_REGION: str = os.environ.get("LLM_SECONDARY_REGION", "us-central1")

    # === PROVISIONED THROUGHPUT (GSU) WEIGHTS ===
    # Vertex AI converts raw tokens to GSU-weighted tokens before measuring
    # against your provisioned throughput quota:
    #   1 fresh input token  = 1.0 GSU token
    #   1 output token       = 4.0 GSU tokens
    #   1 cached input token = 0.1 GSU tokens
    # peak_tokens_per_sec in cost_breakdown uses these weights so the value
    # maps directly to the GSU capacity you need to provision.
    GSU_WEIGHT_FRESH_INPUT: float = 1.0
    GSU_WEIGHT_OUTPUT: float = 4.0
    GSU_WEIGHT_CACHED_INPUT: float = 0.1

    # === PIPELINE PARALLELISM ===
    # Default number of ThreadPoolExecutor workers for LLM / DB nodes.
    # Override per-request via the max_workers field in the API payload.
    DEFAULT_PIPELINE_WORKERS: int = int(os.environ.get("DEFAULT_PIPELINE_WORKERS", "10"))

    # === LOGGING ===
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(levelname)s - %(message)s"

    # === LangGraph Pipeline Mode ===
    INCLUDE_SUPPORT_CORRELATION: bool = False

    # =====================================================================
    # Section 2 — Training & Evidence Pipeline
    # =====================================================================

    # === GCS ===
    GCS_BUCKET_NAME: str = "ihg-de-dev-hdp"
    GCS_HOCR_PREFIX: str = "dev/etl/emr/chart/hocr/hro/ds=2024"

    # === EVIDENCE DATA ===
    EVIDENCE_CSV: str = "./data/evidence_data.csv"

    # === PATHS ===
    OUTPUT_DIR: str = "./output"
    TEMP_DIR: str = "./temp"

    # === EVIDENCE DATA CLEANING ===
    MIN_EVIDENCE_LENGTH: int = 10
    MAX_EVIDENCE_LENGTH: int = 500
    MIN_WORDS: int = 3
    MIN_CONTENT_LENGTH: int = 8

    # === FUZZY MATCHING ===
    FUZZY_MATCH_THRESHOLD: float = 0.9
    CASE_SENSITIVE_MATCHING: bool = False

    # === PARALLEL PROCESSING ===
    MAX_WORKERS: Optional[int] = None
    BATCH_TIMEOUT: int = 600

    # === DATASET SPLITS ===
    TRAIN_RATIO: float = 0.7
    VAL_RATIO: float = 0.15

    # === EVIDENCE WINDOWS ===
    EVIDENCE_WINDOW_SIZE: int = 21
    CREATE_MULTIPLE_WINDOWS: bool = True
    MIN_WINDOW_SIZE: int = 10
    WINDOW_POSITIONS: List[str] = field(default_factory=lambda: ["start", "center", "end"])

    # === WINDOW TRIPLET GENERATION ===
    MIN_TRIPLETS_PER_CODE: int = 50
    MAX_TRIPLETS_PER_EVIDENCE: int = 50
    MAX_TRIPLETS_PER_CODE: int = 500
    NEGATIVES_PER_PAIR: int = 3

    TRIPLET_COMBINATION_WEIGHTS: Dict[str, float] = field(default_factory=lambda: {
        'W-W-W': 0.30,
        'W-W-D': 0.25,
        'W-D-W': 0.25,
        'W-D-D': 0.20,
    })

    HARD_NEGATIVE_RATIO: float = 0.4
    SEMI_HARD_NEGATIVE_RATIO: float = 0.3

    # === MEDGEMMA ENDPOINT (for Gemini client fallback + LLM evidence cleaner) ===
    # MEDGEMMA_ENDPOINT: str = "projects/ihg-de-dev/locations/us-east4/endpoints/2580206344715894784"

    # === LLM INFERENCE (training-era settings, kept for llm_evidence_cleaner etc.) ===
    BATCH_SIZE: int = 32
    TEMPERATURE: float = 0.2
    MAX_OUTPUT_TOKENS: int = 4000

    # === WINDOWING (content filter era) ===
    WINDOW_SIZE: int = 128
    OVERLAP: float = 0.5

    # === DECISION THRESHOLDS (content filter era) ===
    STRONG: float = 0.65
    BASE: float = 0.50
    ASSIST: float = 0.60
    MED_YES: float = 0.70
    MED_NO: float = 0.30
    GEMINI_WEIGHT: float = 0.6
    MEDGEMMA_WEIGHT: float = 0.4

    # === INFERENCE (training pipeline inference) ===
    INFERENCE_WINDOW_SIZE: int = 21
    INFERENCE_OVERLAP: float = 0.5
    INFERENCE_MIN_CHUNK_SIZE: int = 10
    TOP_K_SIMILAR: int = 10
    DEFAULT_SCORING_METHOD: str = "relative"
    SIMILARITY_THRESHOLD: float = 0.85
    CONSENSUS_THRESHOLD: int = 3
    CONFIDENCE_THRESHOLD: float = 0.7

    # === BERT MODEL PATH (fine-tuned LoRA checkpoint) ===
    LORA_CHECKPOINT_PATH: str = "/home/vijaydev_chevireddi_ibx_com/nlp-riskadj-ml/lora_trained_moodel_50k_charts_100min_100max/best"

    # === EVALUATION ===
    EVALUATION_SAMPLE_SIZE: Optional[int] = None
    SAVE_EVALUATION_SAMPLES: bool = True
    MAX_EVALUATION_SAMPLES: int = 100

    # === BACKWARD COMPATIBILITY ALIASES ===
    # Training-era code references CONFIG.VERTEX_GEMINI_MODEL; map to GEMINI_MODEL
    @property
    def VERTEX_GEMINI_MODEL(self) -> str:
        return self.GEMINI_MODEL

    # =====================================================================
    # Derived Properties
    # =====================================================================

    @property
    def test_ratio(self) -> float:
        return 1.0 - self.TRAIN_RATIO - self.VAL_RATIO

    @property
    def vector_db_path(self) -> str:
        return os.path.join(self.OUTPUT_DIR, "vector_db")

    @property
    def train_vector_db_path(self) -> str:
        return os.path.join(self.OUTPUT_DIR, "train_vector_db")

    @property
    def evidence_windows_file(self) -> str:
        return os.path.join(self.OUTPUT_DIR, "evidence_windows.jsonl")

    @property
    def train_evidence_windows_file(self) -> str:
        return os.path.join(self.OUTPUT_DIR, "train_evidence_windows.jsonl")

    @property
    def test_evidence_windows_file(self) -> str:
        return os.path.join(self.OUTPUT_DIR, "test_evidence_windows.jsonl")

    def __post_init__(self):
        os.makedirs(self.OUTPUT_DIR, exist_ok=True)
        os.makedirs(self.TEMP_DIR, exist_ok=True)

    def validate_config(self) -> bool:
        errors = []
        if not self.GCS_BUCKET_NAME:
            errors.append("GCS_BUCKET_NAME is required")
        if not self.EVIDENCE_CSV:
            errors.append("EVIDENCE_CSV path is required")
        elif not os.path.exists(self.EVIDENCE_CSV):
            errors.append(f"Evidence CSV not found: {self.EVIDENCE_CSV}")
        if abs(self.TRAIN_RATIO + self.VAL_RATIO + self.test_ratio - 1.0) > 0.001:
            errors.append("Train/Val/Test ratios must sum to 1.0")
        if not 0 <= self.FUZZY_MATCH_THRESHOLD <= 1:
            errors.append("FUZZY_MATCH_THRESHOLD must be between 0 and 1")
        weight_sum = sum(self.TRIPLET_COMBINATION_WEIGHTS.values())
        if abs(weight_sum - 1.0) > 0.001:
            errors.append(f"TRIPLET_COMBINATION_WEIGHTS must sum to 1.0, got {weight_sum}")
        if errors:
            print("Configuration errors:")
            for error in errors:
                print(f"  - {error}")
            return False
        return True


SOLUTION_V2_CONFIG = SolutionV2Config()
CONFIG = SOLUTION_V2_CONFIG
