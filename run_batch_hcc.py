"""
Batch HCC Pipeline Runner

Processes all hOCR files in a GCS bucket through the HCC LangGraph
pipeline and writes per-chart JSON results to a local output directory.

Key behaviours:
  • Lists every hOCR file under the GCS path and sorts them by size
    (ascending — smallest charts processed first).
  • Skips any chart whose output JSON already exists in the output directory
    so re-runs are safe and incremental.
  • Saves a `batch_summary.json` with aggregate stats after all charts are done.

Usage:
    python -m run_batch_hcc \\
        --gcs-path gs://your-bucket/path/to/hocr/ \\
        --output-dir ./hcc_output/

    # Verbose + cost tracking:
    python -m run_batch_hcc \\
        --gcs-path gs://your-bucket/hocr/ \\
        --output-dir ./hcc_output/ \\
        --verbose --track-cost

    # Include MEAT/TAMPER support correlation:
    python -m run_batch_hcc \\
        --gcs-path gs://your-bucket/hocr/ \\
        --output-dir ./hcc_output/ \\
        --with-support
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from datetime import datetime
from typing import List, Optional, Tuple

from google.cloud import storage


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
for _noisy in ("urllib3", "google", "google.auth", "google.api_core",
               "httpx", "httpcore", "asyncio"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

logger = logging.getLogger("batch_hcc")


# ---------------------------------------------------------------------------
# GCS helpers
# ---------------------------------------------------------------------------

_HOCR_EXTENSIONS = ("_hocr.txt", ".hocr.txt", ".hocr", ".hcor")


def _parse_gcs_path(gcs_path: str) -> Tuple[str, str]:
    """Parse ``gs://bucket/prefix`` → ``(bucket_name, prefix)``."""
    match = re.match(r"^gs://([^/]+)/?(.*)$", gcs_path)
    if not match:
        raise ValueError(
            f"Invalid GCS path: {gcs_path!r}. Expected gs://bucket[/prefix/]"
        )
    bucket_name = match.group(1)
    prefix = match.group(2)
    if prefix and not prefix.endswith("/"):
        prefix += "/"
    return bucket_name, prefix


def list_hocr_files_sorted_by_size(gcs_path: str) -> List[Tuple[str, int]]:
    """
    Return all hOCR files under *gcs_path* sorted by size ascending.

    Returns a list of ``(gs_uri, size_in_bytes)`` tuples, smallest first.
    """
    bucket_name, prefix = _parse_gcs_path(gcs_path)
    client = storage.Client()
    bucket = client.bucket(bucket_name)

    logger.info(f"Scanning gs://{bucket_name}/{prefix} for hOCR files …")

    chart_files: List[Tuple[str, int]] = []
    for blob in bucket.list_blobs(prefix=prefix):
        if blob.name.endswith("/"):
            continue
        lower = blob.name.lower()
        if any(lower.endswith(ext) for ext in _HOCR_EXTENSIONS):
            gs_uri = f"gs://{bucket_name}/{blob.name}"
            chart_files.append((gs_uri, blob.size or 0))

    chart_files.sort(key=lambda x: x[1])

    logger.info(f"Found {len(chart_files)} hOCR file(s)")
    if chart_files:
        logger.info(
            f"  Smallest : {chart_files[0][0].split('/')[-1]}  "
            f"({chart_files[0][1]:,} bytes)"
        )
        logger.info(
            f"  Largest  : {chart_files[-1][0].split('/')[-1]}  "
            f"({chart_files[-1][1]:,} bytes)"
        )

    return chart_files


def _chart_id_from_uri(uri: str) -> str:
    """Extract a clean chart ID from an hOCR GCS URI."""
    name = uri.split("/")[-1]
    for ext in _HOCR_EXTENSIONS:
        if name.endswith(ext):
            return name[: -len(ext)]
    # Fall back: strip last dot-extension
    return name.rsplit(".", 1)[0] if "." in name else name


def _safe_id(chart_id: str) -> str:
    """Sanitise chart_id so it can be used in a filename."""
    return re.sub(r"[^\w\-]", "_", chart_id)


def _expected_output_path(output_dir: str, chart_id: str) -> str:
    """Return the path that ``run_hcc_pipeline`` will write for this chart."""
    return os.path.join(output_dir, f"{_safe_id(chart_id)}_hcc_results.json")


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def run_batch(
    gcs_path: str,
    output_dir: str,
    verbose: bool = False,
    include_support: bool = False,
    track_token_usage: bool = False,
    track_cost: bool = False,
) -> dict:
    """
    Process all hOCR charts in *gcs_path* through the HCC pipeline.

    Charts whose output JSON already exists in *output_dir* are skipped so
    the function is safe to call multiple times (incremental / resumable).
    """
    # Import here so the heavy model weights are only loaded when we actually
    # run (not when the module is imported for inspection).
    from hcc_inference_langgraph import run_hcc_pipeline
    from hcc_code_mapper import initialize_shared_embedder

    batch_start = time.time()

    logger.info("=" * 80)
    logger.info("BATCH HCC PIPELINE")
    logger.info("=" * 80)
    logger.info(f"GCS source   : {gcs_path}")
    logger.info(f"Output dir   : {output_dir}")
    logger.info(f"With support : {include_support}")
    logger.info(f"Track cost   : {track_cost}")
    logger.info(f"Verbose      : {verbose}")
    logger.info("=" * 80)

    # Create the Vertex AI embedding client once so that every HCCCodeMapper
    # created per chart reuses the same authenticated session.
    logger.info("Initializing Vertex AI embedding client (once for all charts)...")
    if initialize_shared_embedder():
        logger.info("Vertex AI embedder ready — will be reused for all charts.")
    else:
        logger.warning(
            "Vertex AI embedder failed to initialize at startup. "
            "Each chart will attempt to create its own client (slower)."
        )

    chart_files = list_hocr_files_sorted_by_size(gcs_path)
    if not chart_files:
        logger.error("No hOCR files found. Check the GCS path and file extensions.")
        return {"error": "No hOCR files found", "charts_processed": 0}

    os.makedirs(output_dir, exist_ok=True)

    total = len(chart_files)
    results_summary: List[dict] = []

    skipped = 0
    for idx, (gs_uri, file_size) in enumerate(chart_files, 1):
        chart_id = _chart_id_from_uri(gs_uri)
        chart_name = gs_uri.split("/")[-1]
        output_path = _expected_output_path(output_dir, chart_id)

        logger.info("")
        logger.info(f"[{idx}/{total}] {chart_name}  ({file_size:,} bytes)")
        logger.info("-" * 60)

        # ── Skip if already processed ──────────────────────────────────────
        if os.path.exists(output_path):
            logger.info(f"  SKIP — output already exists: {output_path}")
            skipped += 1
            results_summary.append({
                "chart_index": idx,
                "chart_id": chart_id,
                "gcs_uri": gs_uri,
                "file_size_bytes": file_size,
                "status": "skipped",
                "output_path": output_path,
                "execution_time_seconds": 0,
                "error": None,
            })
            continue

        # ── Run pipeline ────────────────────────────────────────────────────
        chart_start = time.time()
        chart_result: dict = {
            "chart_index": idx,
            "chart_id": chart_id,
            "gcs_uri": gs_uri,
            "file_size_bytes": file_size,
            "status": "pending",
            "output_path": output_path,
            "execution_time_seconds": 0,
            "valid_evidence_spans": 0,
            "unique_codes": 0,
            "hcc_retrieval_accepted": 0,
            "hcc_family_accepted": 0,
            "hcc_rejected": 0,
            "error": None,
        }

        try:
            result = run_hcc_pipeline(
                hocr_uri=gs_uri,
                output_dir=output_dir,
                verbose=verbose,
                include_support=include_support,
                track_token_usage=track_token_usage,
                track_cost=track_cost,
            )

            elapsed = time.time() - chart_start
            stats = result.get("stats", {})

            chart_result.update({
                "status": "completed",
                "execution_time_seconds": round(elapsed, 2),
                "valid_evidence_spans": stats.get("valid_evidence_spans", 0),
                "unique_codes": stats.get("unique_codes", 0),
                "hcc_retrieval_accepted": stats.get("hcc_retrieval_accepted", 0),
                "hcc_family_accepted": stats.get("hcc_family_accepted", 0),
                "hcc_rejected": stats.get("hcc_rejected", 0),
            })

            logger.info(
                f"  OK  {elapsed:.1f}s — "
                f"{chart_result['valid_evidence_spans']} valid spans, "
                f"{chart_result['unique_codes']} unique codes  →  {output_path}"
            )

        except Exception as exc:
            elapsed = time.time() - chart_start
            chart_result.update({
                "status": "failed",
                "execution_time_seconds": round(elapsed, 2),
                "error": str(exc),
            })
            logger.error(f"  FAILED after {elapsed:.1f}s: {exc}")
            import traceback
            logger.debug(traceback.format_exc())

        results_summary.append(chart_result)

    # ── Batch summary ────────────────────────────────────────────────────────
    batch_elapsed = time.time() - batch_start
    completed = [r for r in results_summary if r["status"] == "completed"]
    failed    = [r for r in results_summary if r["status"] == "failed"]

    summary = {
        "batch_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "gcs_source": gcs_path,
        "output_dir": output_dir,
        "total_charts": total,
        "completed": len(completed),
        "skipped": skipped,
        "failed": len(failed),
        "total_execution_time_seconds": round(batch_elapsed, 2),
        "avg_time_per_chart_seconds": (
            round(batch_elapsed / (len(completed) or 1), 2)
        ),
        "total_valid_spans": sum(r.get("valid_evidence_spans", 0) for r in completed),
        "total_unique_codes": sum(r.get("unique_codes", 0) for r in completed),
        "charts": results_summary,
    }

    summary_path = os.path.join(output_dir, "batch_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info("")
    logger.info("=" * 80)
    logger.info("BATCH COMPLETE")
    logger.info("=" * 80)
    logger.info(f"  Total charts    : {total}")
    logger.info(f"  Completed       : {len(completed)}")
    logger.info(f"  Skipped (exist) : {skipped}")
    logger.info(f"  Failed          : {len(failed)}")
    logger.info(
        f"  Total time      : {batch_elapsed:.1f}s  "
        f"({batch_elapsed / 60:.1f} min)"
    )
    logger.info(f"  Total valid spans  : {summary['total_valid_spans']}")
    logger.info(f"  Total unique codes : {summary['total_unique_codes']}")
    logger.info(f"  Summary saved to   : {summary_path}")
    logger.info("=" * 80)

    if failed:
        logger.warning("\nFailed charts:")
        for r in failed:
            logger.warning(f"  - {r['chart_id']}: {r['error']}")

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run the HCC LangGraph pipeline on every hOCR file "
            "in a GCS bucket, smallest-first.  Already-processed charts "
            "(output JSON exists) are skipped automatically."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic run:
  python -m run_batch_hcc \\
      --gcs-path gs://my-bucket/hocr_charts/ \\
      --output-dir ./hcc_output/

  # Resume after interruption (skips completed charts automatically):
  python -m run_batch_hcc \\
      --gcs-path gs://my-bucket/hocr_charts/ \\
      --output-dir ./hcc_output/

  # Full pipeline with MEAT/TAMPER + cost tracking:
  python -m run_batch_hcc \\
      --gcs-path gs://my-bucket/hocr_charts/ \\
      --output-dir ./hcc_output/ \\
      --with-support --track-cost --verbose
        """,
    )

    parser.add_argument(
        "--gcs-path",
        required=True,
        help="GCS path containing hOCR files (e.g. gs://bucket/path/to/hocr/)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        required=True,
        help="Local directory to save per-chart JSON results",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose/debug logging in the pipeline",
    )
    parser.add_argument(
        "--with-support",
        action="store_true",
        default=False,
        help="Enable MEAT/TAMPER support correlation (default: DX-only)",
    )
    parser.add_argument(
        "--track-tokens",
        action="store_true",
        help="Include raw token counts in each output JSON",
    )
    parser.add_argument(
        "--track-cost",
        action="store_true",
        help="Compute per-span / per-node USD cost breakdown in each output JSON",
    )

    args = parser.parse_args()

    try:
        summary = run_batch(
            gcs_path=args.gcs_path,
            output_dir=args.output_dir,
            verbose=args.verbose,
            include_support=args.with_support,
            track_token_usage=args.track_tokens,
            track_cost=args.track_cost,
        )
        return 1 if summary.get("failed") else 0

    except Exception as exc:
        logger.exception(f"Batch run failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
