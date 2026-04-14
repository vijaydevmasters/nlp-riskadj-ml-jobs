"""
FastAPI Service for HCC Medical Coding Inference Pipeline - ASYNC VERSION

Uses background tasks and job polling to handle long-running inference (15+ min).

Architecture:
- POST /process-chart → Returns job_id immediately (LangGraph agentic pipeline)
- GET /jobs/{job_id} → Poll for per-node status/results
- Background worker processes the chart asynchronously via LangGraph

HCC LangGraph Pipeline:
1. parse_hocr          - Parse hOCR content into pages and paragraphs
2. classify_paragraphs - 3-bucket classification (DIAGNOSIS, SUPPORT, OTHER)
3. extract_diagnosis_spans - Extract individual single-diagnosis spans with
                             enhanced search text for ICD-10 lookup
4. correlation_node    - MEAT/TAMPER evidence correlation per span
                         (or bypass in DX-only mode)
5. hybrid_search_hcc   - Hybrid keyword + semantic search in HCC_DX_EMBEDDING table
6. llm_judge_with_family - Two-stage LLM judge:
                           Stage 1: check retrievals for perfect match
                           Stage 2: family-code expansion when no direct match
7. build_output        - Assemble final output JSON with rejected spans + reasoning
"""

import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict, List, Optional
from uuid import uuid4
from datetime import datetime
import threading

from fastapi import FastAPI, HTTPException, BackgroundTasks
from pydantic import BaseModel, Field

from config import SOLUTION_V2_CONFIG as CONFIG

from hcc_pipeline_shared import (
    gcs_read_text,
    extract_chart_id_from_path,
    parse_hocr_node,
    classify_paragraphs_node,
    meat_tamper_correlation_node,
    bypass_support_correlation_node,
    PipelineOutput,
)
from hcc_inference_langgraph import (
    HCCPipelineState,
    hcc_extract_diagnosis_spans_node,
    hybrid_search_hcc_node,
    llm_judge_with_family_node,
    build_hcc_output_node,
    build_hcc_pipeline,
    _compute_hcc_cost,
)
from hcc_code_mapper import initialize_shared_embedder
from langgraph.graph import StateGraph, END

try:
    from google.cloud import storage
    HAS_GCS = True
except ImportError:
    HAS_GCS = False
    storage = None

logging.basicConfig(
    level=logging.WARNING,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("google").setLevel(logging.WARNING)
logging.getLogger("google.auth").setLevel(logging.WARNING)
logging.getLogger("google.api_core").setLevel(logging.WARNING)
logging.getLogger("google_genai").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("asyncio").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

jobs: Dict[str, Dict] = {}
jobs_lock = threading.Lock()


# ============================================================================
# Lifespan Management
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown"""
    logger.info("=" * 60)
    logger.info("INITIALIZING HCC MEDICAL CODING API (ASYNC)")
    logger.info("=" * 60)
    logger.info(f"HCC table: {CONFIG.PG_SCHEMA}.{CONFIG.TABLE_NAME}")
    logger.info(f"Embedding model: {CONFIG.EMBEDDING_MODEL}")
    logger.info(f"LLM model: {CONFIG.GEMINI_MODEL}")
    logger.info("=" * 60)

    logger.info("Initializing Vertex AI embedding client (once)...")
    ok = initialize_shared_embedder()
    if ok:
        logger.info("Vertex AI embedder ready — will be reused for all requests.")
    else:
        logger.warning(
            "Vertex AI embedder failed to initialize at startup. "
            "Each process-chart call will attempt to create its own client."
        )

    yield

    logger.info("Shutting down...")


app = FastAPI(
    title="HCC Medical Coding Inference API (Async)",
    description="Async end-to-end medical chart processing with HCC two-stage LLM-judge pipeline.",
    version="4.0.0-hcc",
    lifespan=lifespan
)


# ============================================================================
# Pydantic Models
# ============================================================================

class ProcessChartRequest(BaseModel):
    """Request model for complete HCC pipeline (LangGraph agentic inference)

    Pipeline nodes:
    1. parse_hocr - Parse hOCR content
    2. classify_paragraphs - 3-bucket classification (DIAGNOSIS / SUPPORT / OTHER)
    3. extract_diagnosis_spans - Extract individual single-diagnosis spans with
                                 enhanced ICD-10 search text
    4. correlation_node - MEAT/TAMPER correlation (with-support) or bypass (dx-only)
    5. hybrid_search_hcc - Hybrid keyword + semantic HCC code search
    6. llm_judge_with_family - Two-stage LLM judge with family-code expansion
    7. build_output - Build final output with accepted + rejected spans
    """
    hocr_uri: str = Field(..., description="GCS URI or local path to hOCR file")
    pjt_id: str = Field(..., description="Chart type / project ID to scope DB lookups: 'MA' (Medicare Advantage) or 'HIX' (Health Insurance Exchange).")
    include_support: bool = Field(..., description="If True, perform MEAT/TAMPER correlation. If False, DX-only mode.")
    max_workers: int = Field(..., description="Number of parallel ThreadPoolExecutor workers for LLM and DB nodes (1–50). Lower for dev (rate-limited) environments, raise for prod.")
    verbose: bool = Field(False, description="If True, enables verbose debug logging")
    debug_output_folder: Optional[str] = Field(None, description="Local folder to save debug JSON files (only used when verbose=True)")
    track_token_usage: bool = Field(False, description="If True, track input/output tokens per LLM call")
    track_cost: bool = Field(False, description="If True, compute per-span and per-node USD cost breakdown")

    def get_pjt_id(self) -> str:
        """Validate and return the uppercased PJT_ID."""
        val = self.pjt_id.upper().strip()
        if val not in ("MA", "HIX"):
            raise ValueError(f"pjt_id must be 'MA' or 'HIX', got '{self.pjt_id}'")
        return val


class JobStatusResponse(BaseModel):
    """Response model for job status"""
    job_id: str
    status: str
    progress: Optional[str] = None
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    chart_id: Optional[str] = None
    results: Optional[Dict] = None
    error: Optional[str] = None


class JobSubmissionResponse(BaseModel):
    """Response when job is submitted"""
    job_id: str
    status: str
    status_url: str
    message: str


# ============================================================================
# Job Management
# ============================================================================

def update_job_status(job_id: str, **kwargs):
    """Thread-safe job status update"""
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(kwargs)
            logger.info(f"Job {job_id}: {kwargs.get('status', '')} - {kwargs.get('progress', '')}")


def create_job(job_id: str, chart_id: str) -> Dict:
    """Create a new job entry"""
    job = {
        "job_id": job_id,
        "chart_id": chart_id,
        "status": "queued",
        "progress": "Queued for processing",
        "created_at": datetime.now().isoformat(),
        "started_at": None,
        "completed_at": None,
        "results": None,
        "error": None
    }
    with jobs_lock:
        jobs[job_id] = job
    return job


# ============================================================================
# Background Processing
# ============================================================================

def _build_hcc_pipeline_with_status_updates(job_id: str, include_support: bool = False):
    """
    Build the HCC LangGraph pipeline with node wrappers that update job status.

    Each of the 7 nodes gets wrapped so that job progress is reported
    before and after execution, giving real-time visibility to the caller.
    """
    if include_support:
        correlation_node_fn = meat_tamper_correlation_node
        correlation_label = "Correlating diagnosis spans with MEAT/TAMPER evidence"
    else:
        correlation_node_fn = bypass_support_correlation_node
        correlation_label = "Bypassing MEAT/TAMPER correlation (DX-only mode)"

    NODE_LABELS = {
        "parse_hocr": ("Parsing hOCR content", parse_hocr_node),
        "classify_paragraphs": ("Classifying paragraphs (DIAGNOSIS / SUPPORT / OTHER)", classify_paragraphs_node),
        "extract_diagnosis_spans": ("Extracting single-diagnosis spans with enhanced search text", hcc_extract_diagnosis_spans_node),
        "correlation_node": (correlation_label, correlation_node_fn),
        "hybrid_search_hcc": ("Hybrid HCC code search (keyword + semantic + RRF)", hybrid_search_hcc_node),
        "llm_judge_with_family": ("Two-stage LLM judge (retrieval match + family expansion)", llm_judge_with_family_node),
        "build_output": ("Building final HCC output", build_hcc_output_node),
    }

    node_order = list(NODE_LABELS.keys())
    total = len(node_order)

    def make_wrapper(node_name: str, label: str, node_fn, step_num: int):
        def wrapper(state: HCCPipelineState) -> HCCPipelineState:
            update_job_status(
                job_id,
                progress=f"Step {step_num}/{total}: {label}..."
            )
            result = node_fn(state)
            if result.get("error"):
                update_job_status(
                    job_id,
                    progress=f"Step {step_num}/{total}: {label} - ERROR: {result['error']}"
                )
            else:
                update_job_status(
                    job_id,
                    progress=f"Step {step_num}/{total}: {label} - Complete"
                )
            return result
        return wrapper

    workflow = StateGraph(HCCPipelineState)

    for step_num, node_name in enumerate(node_order, 1):
        label, node_fn = NODE_LABELS[node_name]
        wrapped = make_wrapper(node_name, label, node_fn, step_num)
        workflow.add_node(node_name, wrapped)

    workflow.set_entry_point("parse_hocr")
    workflow.add_edge("parse_hocr", "classify_paragraphs")
    workflow.add_edge("classify_paragraphs", "extract_diagnosis_spans")
    workflow.add_edge("extract_diagnosis_spans", "correlation_node")
    workflow.add_edge("correlation_node", "hybrid_search_hcc")
    workflow.add_edge("hybrid_search_hcc", "llm_judge_with_family")
    workflow.add_edge("llm_judge_with_family", "build_output")
    workflow.add_edge("build_output", END)

    return workflow.compile()


def process_chart_background(job_id: str, request: ProcessChartRequest):
    """Background task to process chart using the HCC LangGraph agentic pipeline."""
    import json as _json
    import re as _re

    try:
        chart_id = extract_chart_id_from_path(request.hocr_uri)

        include_support = request.include_support
        pjt_id = request.get_pjt_id()
        mode_str = "MEAT/TAMPER Validation" if include_support else "DX-Only"

        update_job_status(
            job_id,
            status="running",
            chart_id=chart_id,
            started_at=datetime.now().isoformat(),
            progress=f"Loading hOCR content... (Mode: {mode_str}, PJT_ID: {pjt_id})"
        )

        start_time = time.time()

        hocr_content = gcs_read_text(request.hocr_uri)
        logger.info(f"Loaded hOCR for chart {chart_id} ({len(hocr_content):,} chars)")

        max_workers = max(1, min(request.max_workers, 50))

        update_job_status(job_id, progress=f"Building HCC LangGraph pipeline ({mode_str}, workers={max_workers})...")
        pipeline = _build_hcc_pipeline_with_status_updates(job_id, include_support=include_support)

        initial_state: HCCPipelineState = {
            "hocr_content": hocr_content,
            "chart_id": chart_id,
            "pjt_id": pjt_id,
            "verbose": request.verbose,
            "track_token_usage": request.track_token_usage or request.track_cost,
            "track_cost": request.track_cost,
            "max_workers": max_workers,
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

        final_state = pipeline.invoke(initial_state)

        if final_state.get("error"):
            raise RuntimeError(f"Pipeline failed: {final_state['error']}")

        output: PipelineOutput = final_state.get("output")
        if not output:
            raise RuntimeError("Pipeline completed but no output generated")

        execution_time = time.time() - start_time

        results_dict = {
            "chart_id": output.chart_id,
            "pjt_id": pjt_id,
            "processed_at": output.processed_at,
            "execution_time_seconds": round(execution_time, 2),
            "pipeline_type": "hcc_langgraph_meat_tamper" if include_support else "hcc_langgraph_dx_only",
            "pipeline_mode": mode_str,
            "max_workers": max_workers,
            "stats": {
                "total_pages": output.total_pages,
                "total_paragraphs": output.total_paragraphs,
                "classification_summary": output.classification_summary,
                "diagnosis_paragraphs": output.diagnosis_paragraphs,
                "total_spans": output.total_spans,
                "valid_evidence_spans": output.valid_evidence_spans,
                "unique_codes": output.unique_codes,
                "hcc_retrieval_accepted": final_state.get("stats", {}).get("hcc_retrieval_accepted", 0),
                "hcc_family_accepted": final_state.get("stats", {}).get("hcc_family_accepted", 0),
                "hcc_rejected": final_state.get("stats", {}).get("hcc_rejected", 0),
                "hcc_not_diagnosis": final_state.get("stats", {}).get("hcc_not_diagnosis", 0),
                "meat_tamper_correlation": final_state.get("stats", {}).get("meat_tamper_correlation", {}),
            },
            "evidence_spans": output.evidence_spans,
            "rejected_spans": final_state.get("rejected_spans", []),
            "clinical_summary": output.clinical_summary,
            "classification_summary": output.classification_summary,
        }

        if request.track_token_usage or request.track_cost:
            token_usage = final_state.get("stats", {}).get("token_usage", {})
            if token_usage:
                results_dict["token_usage"] = token_usage
                if request.track_cost:
                    results_dict["cost_breakdown"] = _compute_hcc_cost(token_usage)

        if request.verbose and request.debug_output_folder:
            try:
                debug_folder = Path(request.debug_output_folder)
                debug_folder.mkdir(parents=True, exist_ok=True)
                safe_id = _re.sub(r'[^\w\-]', '_', chart_id)

                results_path = debug_folder / f"{safe_id}_hcc_results.json"
                with open(results_path, 'w', encoding='utf-8') as f:
                    _json.dump(results_dict, f, indent=2, ensure_ascii=False)

                logger.info(f"Debug results saved to: {results_path}")
            except Exception as dbg_err:
                logger.warning(f"Failed to save debug files: {dbg_err}")

        update_job_status(
            job_id,
            status="completed",
            completed_at=datetime.now().isoformat(),
            progress="Processing complete",
            results=results_dict,
        )

        logger.info(
            f"Job {job_id} completed in {execution_time:.1f}s — "
            f"{output.valid_evidence_spans} valid spans, "
            f"{output.unique_codes} unique codes"
        )

    except Exception as e:
        logger.exception(f"Job {job_id} failed: {e}")
        update_job_status(
            job_id,
            status="failed",
            completed_at=datetime.now().isoformat(),
            progress="Processing failed",
            error=str(e),
        )


# ============================================================================
# Health Endpoints
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "hcc-medical-coding-api-async",
        "version": "4.0.0-hcc",
        "pipeline": "HCC two-stage LLM-judge (LangGraph)",
        "hcc_table": f"{CONFIG.PG_SCHEMA}.{CONFIG.TABLE_NAME}",
        "embedding_model": CONFIG.EMBEDDING_MODEL,
        "llm_model": CONFIG.GEMINI_MODEL,
        "active_jobs": len([j for j in jobs.values() if j["status"] == "running"]),
        "total_jobs": len(jobs),
    }


@app.get("/api/v1/config")
async def get_config():
    """Get current configuration"""
    return {
        "gemini_model": CONFIG.GEMINI_MODEL,
        "embedding_model": CONFIG.EMBEDDING_MODEL,
        "search_top_k": CONFIG.SEARCH_TOP_K,
        "family_max_codes": CONFIG.FAMILY_MAX_CODES,
        "rrf_semantic_weight": CONFIG.RRF_SEMANTIC_WEIGHT,
        "rrf_keyword_weight": CONFIG.RRF_KEYWORD_WEIGHT,
        "processing_mode": "async",
        "postgresql": {
            "host": CONFIG.PG_HOST,
            "port": CONFIG.PG_PORT,
            "database": CONFIG.PG_DATABASE,
            "schema": CONFIG.PG_SCHEMA,
            "table": CONFIG.TABLE_NAME,
        },
    }


# ============================================================================
# Diagnostics Endpoint
# ============================================================================

@app.get("/api/v1/diagnostics")
async def diagnostics():
    """
    Probe each component that HCCCodeMapper depends on and report exactly
    which one is failing.  Safe to call at any time — read-only checks only.

    Checks (in the same order HCCCodeMapper.initialize() runs them):
      1. gcp_auth          — google.auth.default() resolves a project
      2. gcs_model_path    — GCS bucket/prefix is reachable and non-empty
      3. embedding_model   — shared embedder is already loaded in memory
      4. cloudsql_user     — service-account email is resolvable (metadata or PG_USER env)
      5. cloudsql_connect  — a real psycopg2/pg8000 connection can be opened
    """
    import traceback as _tb

    results: dict = {}
    overall_ok = True

    # ── 1. GCP auth ──────────────────────────────────────────────────────────
    try:
        import google.auth as _gauth
        _, project = _gauth.default()
        if not project:
            raise RuntimeError("google.auth.default() returned no project")
        results["gcp_auth"] = {"ok": True, "project": project}
    except Exception as exc:
        results["gcp_auth"] = {
            "ok": False,
            "error": str(exc),
            "hint": (
                "Run 'gcloud auth application-default login' locally, "
                "or check that the Cloud Run service account has the correct IAM bindings."
            ),
        }
        overall_ok = False

    # ── 2. GCS model path ────────────────────────────────────────────────────
    model_path = CONFIG.FINETUNED_EMBEDDING_MODEL_PATH
    if model_path.startswith("gs://"):
        try:
            from google.cloud import storage as _gcs
            without_scheme = model_path[len("gs://"):]
            bucket_name, _, blob_prefix = without_scheme.partition("/")
            client = _gcs.Client()
            blobs = list(client.list_blobs(bucket_name, prefix=blob_prefix, max_results=1))
            if not blobs:
                raise FileNotFoundError(
                    f"No files found at {model_path}. "
                    "Check the bucket name, prefix, and that the service account "
                    "has Storage Object Viewer on this bucket."
                )
            results["gcs_model_path"] = {"ok": True, "path": model_path}
        except Exception as exc:
            results["gcs_model_path"] = {
                "ok": False,
                "path": model_path,
                "error": str(exc),
                "hint": (
                    "Verify CFG.FINETUNED_EMBEDDING_MODEL_PATH in config.py, "
                    "and that the service account has roles/storage.objectViewer on the bucket."
                ),
            }
            overall_ok = False
    else:
        import os as _os
        path_ok = _os.path.isdir(model_path)
        results["gcs_model_path"] = {
            "ok": path_ok,
            "path": model_path,
            **(
                {}
                if path_ok
                else {
                    "error": f"Local directory not found: {model_path}",
                    "hint": "Update CFG.FINETUNED_EMBEDDING_MODEL_PATH to the correct local path.",
                }
            ),
        }
        if not path_ok:
            overall_ok = False

    # ── 3. Vertex AI embedding client (shared singleton) ─────────────────────
    from hcc_code_mapper import get_shared_embedder
    shared_emb = get_shared_embedder()
    if shared_emb is not None:
        results["embedding_client"] = {
            "ok": True,
            "status": "Vertex AI embedder ready (shared singleton)",
            "endpoint_url": shared_emb.endpoint_url,
        }
    else:
        results["embedding_client"] = {
            "ok": False,
            "status": "NOT initialized — startup initialization failed or was not called",
            "hint": (
                "The lifespan hook calls initialize_shared_embedder() but it failed. "
                "Check that VERTEX_EMBEDDING_ENDPOINT_ID is set and that GCP "
                "credentials are configured."
            ),
        }
        overall_ok = False

    # ── 4. Cloud SQL user resolution ─────────────────────────────────────────
    try:
        from cloudsql_connector import get_db_user
        db_user = get_db_user()
        results["cloudsql_user"] = {"ok": True, "user": db_user}
    except Exception as exc:
        results["cloudsql_user"] = {
            "ok": False,
            "error": str(exc),
            "hint": (
                "Set the PG_USER environment variable to the service account email "
                "(e.g. my-sa@my-project.iam.gserviceaccount.com) so the metadata "
                "server lookup is skipped. This is required when running locally."
            ),
        }
        overall_ok = False

    # ── 5. Cloud SQL connection ───────────────────────────────────────────────
    try:
        from cloudsql_connector import create_connection
        conn = create_connection()
        cur = conn.cursor()
        cur.execute("SELECT 1")
        cur.close()
        conn.close()
        results["cloudsql_connect"] = {
            "ok": True,
            "instance": CONFIG.PG_INSTANCE_CONNECTION_NAME,
            "database": CONFIG.PG_DATABASE,
        }
    except Exception as exc:
        results["cloudsql_connect"] = {
            "ok": False,
            "instance": CONFIG.PG_INSTANCE_CONNECTION_NAME,
            "database": CONFIG.PG_DATABASE,
            "error": str(exc),
            "traceback": _tb.format_exc(),
            "hint": (
                "Common causes in Cloud Run: (1) No VPC Serverless Connector configured — "
                "the connection uses IPTypes.PRIVATE which requires VPC access. "
                "(2) The service account is not granted the Cloud SQL Client IAM role. "
                "(3) The instance connection name in CFG.PG_INSTANCE_CONNECTION_NAME is wrong."
            ),
        }
        overall_ok = False

    return {
        "overall": "ok" if overall_ok else "FAILING",
        "checks": results,
        "config": {
            "embedding_model_path": CONFIG.FINETUNED_EMBEDDING_MODEL_PATH,
            "pg_instance": CONFIG.PG_INSTANCE_CONNECTION_NAME,
            "pg_database": CONFIG.PG_DATABASE,
            "pg_schema": CONFIG.PG_SCHEMA,
            "pg_user_env_set": bool(CONFIG.PG_USER),
        },
    }


# ============================================================================
# Async Job Endpoints
# ============================================================================

@app.post("/api/v1/process-chart", response_model=JobSubmissionResponse)
async def process_chart(request: ProcessChartRequest, background_tasks: BackgroundTasks):
    """
    Submit a chart for processing (returns immediately with job_id).

    The chart will be processed in the background using the HCC LangGraph pipeline.
    Poll GET /api/v1/jobs/{job_id} for real-time status.

    Pipeline modes:
    - With Support (include_support=true or config default): Full MEAT/TAMPER correlation
    - DX-Only (include_support=false): Skip support correlation, output only DX codes

    Pipeline nodes:
    1. parse_hocr - Parse hOCR content
    2. classify_paragraphs - 3-bucket classification (DIAGNOSIS / SUPPORT / OTHER)
    3. extract_diagnosis_spans - Extract individual single-diagnosis spans
    4. correlation_node - MEAT/TAMPER correlation or bypass
    5. hybrid_search_hcc - Hybrid keyword + semantic HCC code search
    6. llm_judge_with_family - Two-stage LLM judge with family-code expansion
    7. build_output - Build final output with accepted + rejected spans
    """
    job_id = str(uuid4())
    chart_id = extract_chart_id_from_path(request.hocr_uri)

    try:
        pjt_id = request.get_pjt_id()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    include_support = request.include_support
    mode_str = "MEAT/TAMPER" if include_support else "DX-Only"

    max_workers = max(1, min(request.max_workers, 50))

    create_job(job_id, chart_id)
    background_tasks.add_task(process_chart_background, job_id, request)

    logger.info(f"Job {job_id} queued for chart {chart_id} (Mode: {mode_str}, PJT_ID: {pjt_id}, Workers: {max_workers})")

    return JobSubmissionResponse(
        job_id=job_id,
        status="queued",
        status_url=f"/api/v1/jobs/{job_id}",
        message=f"Chart processing queued ({mode_str} mode, PJT_ID: {pjt_id}, workers: {max_workers}). Poll status_url for per-node progress updates."
    )


@app.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str):
    """
    Get the status of a processing job.

    Status values:
    - queued: Job is waiting to start
    - running: Job is currently processing
    - completed: Job finished successfully (results available)
    - failed: Job failed (error message available)

    When completed, results includes:
    - evidence_spans: Accepted HCC-coded evidence spans
    - rejected_spans: Rejected spans with reasoning and retrieval details
    - clinical_summary: Code counts and unique codes
    - classification_summary: 3-bucket classification counts
    - stats: Processing statistics including per-stage counts
    """
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        job = jobs[job_id].copy()

    return JobStatusResponse(**job)


@app.get("/api/v1/jobs")
async def list_jobs(status: Optional[str] = None, limit: int = 100):
    """
    List all jobs (optionally filtered by status).

    Query params:
    - status: Filter by status (queued/running/completed/failed)
    - limit: Max number of jobs to return (default: 100)
    """
    with jobs_lock:
        job_list = list(jobs.values())

    if status:
        job_list = [j for j in job_list if j["status"] == status]

    job_list.sort(key=lambda x: x["created_at"], reverse=True)
    job_list = job_list[:limit]

    return {
        "total": len(job_list),
        "jobs": job_list
    }


@app.delete("/api/v1/jobs/{job_id}")
async def delete_job(job_id: str):
    """Delete a job (only completed or failed jobs can be deleted)"""
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

        job = jobs[job_id]

        if job["status"] in ["queued", "running"]:
            raise HTTPException(
                status_code=400,
                detail=f"Cannot delete job in status '{job['status']}'. Wait for completion or failure."
            )

        del jobs[job_id]

    logger.info(f"Job {job_id} deleted")
    return {"message": f"Job {job_id} deleted"}


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
        log_level="info"
    )
