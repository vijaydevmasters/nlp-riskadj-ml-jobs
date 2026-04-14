"""
convert_b64_to_pdf.py
---------------------
Convert base64-encoded files stored in GCS to PDF files on local disk.

Supports two input modes:
  • Single file  – a full gs:// URI pointing to one file
  • Folder       – a gs:// URI ending with '/' (or any prefix) that is used
                   to list all matching blobs under that prefix

Base64 file format (as produced by the pipeline):
  The file content may be either:
    a) raw base64 text                          →  just decode it
    b) "<anything>|<base64>"  (pipe-separated)  →  take the part after the last '|'

Usage
-----
  # Single file
  python convert_b64_to_pdf.py gs://my-bucket/path/to/chart.txt

  # Folder / prefix  (converts every .txt blob under that prefix)
  python convert_b64_to_pdf.py gs://my-bucket/path/to/charts/

  # Custom output directory
  python convert_b64_to_pdf.py gs://my-bucket/path/to/charts/ --output ./pdfs

  # Limit to first N files (useful for spot-checks)
  python convert_b64_to_pdf.py gs://my-bucket/path/to/charts/ --limit 10

  # Filter blobs by suffix (default: .txt)
  python convert_b64_to_pdf.py gs://my-bucket/path/ --suffix .b64
"""

import argparse
import base64
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

from google.cloud import storage
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GCS helpers
# ---------------------------------------------------------------------------

def _parse_gcs_uri(uri: str) -> Tuple[str, str]:
    """Return (bucket_name, prefix/blob_path) from a gs:// URI."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected a gs:// URI, got: {uri!r}")
    without_scheme = uri[len("gs://"):]
    parts = without_scheme.split("/", 1)
    bucket_name = parts[0]
    blob_path = parts[1] if len(parts) > 1 else ""
    return bucket_name, blob_path


def _is_folder_uri(uri: str, blob_path: str) -> bool:
    """Heuristic: treat as a folder if the URI ends with '/' or blob_path has no extension."""
    if uri.endswith("/"):
        return True
    # No dot in the final path component → likely a folder prefix
    final_component = blob_path.rstrip("/").split("/")[-1] if blob_path else ""
    return "." not in final_component


def _list_blobs(bucket: storage.Bucket, prefix: str, suffix: str) -> List[storage.Blob]:
    """List all blobs under *prefix* whose names end with *suffix*."""
    blobs = [
        b for b in bucket.list_blobs(prefix=prefix)
        if b.name.endswith(suffix)
    ]
    return blobs


# ---------------------------------------------------------------------------
# Decode helpers
# ---------------------------------------------------------------------------

def _decode_b64_bytes(raw: bytes) -> bytes:
    """
    Decode a base64 payload.

    The file may look like:
        <metadata>|<base64>   → split on '|', take the last segment
        <base64>              → decode directly
    """
    # Strip surrounding whitespace / newlines
    raw = raw.strip()

    if b"|" in raw:
        raw = raw.rsplit(b"|", 1)[-1].strip()

    # base64.b64decode is tolerant of '\\n' padding; use validate=False for safety
    return base64.b64decode(raw)


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def _convert_blob(
    blob: storage.Blob,
    output_dir: Path,
    stem_override: Optional[str] = None,
) -> bool:
    """
    Download *blob*, decode its base64 content, write the PDF.

    Returns True on success, False on failure.
    """
    try:
        raw_bytes = blob.download_as_bytes()
    except Exception as exc:
        logger.error("Download failed for %s: %s", blob.name, exc)
        return False

    try:
        pdf_bytes = _decode_b64_bytes(raw_bytes)
    except Exception as exc:
        logger.error("Base64 decode failed for %s: %s", blob.name, exc)
        return False

    stem = stem_override or Path(blob.name).stem
    out_path = output_dir / f"{stem}.pdf"

    try:
        out_path.write_bytes(pdf_bytes)
    except Exception as exc:
        logger.error("Write failed for %s: %s", out_path, exc)
        return False

    return True


def convert_single(uri: str, output_dir: Path) -> None:
    """Convert a single GCS blob to PDF."""
    bucket_name, blob_path = _parse_gcs_uri(uri)

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_path)

    if not blob.exists():
        logger.error("Blob not found: %s", uri)
        sys.exit(1)

    logger.info("Converting single file: %s", uri)
    success = _convert_blob(blob, output_dir)

    if success:
        stem = Path(blob_path).stem
        logger.info("Saved → %s", output_dir / f"{stem}.pdf")
    else:
        logger.error("Conversion failed.")
        sys.exit(1)


def convert_folder(
    uri: str,
    output_dir: Path,
    suffix: str,
    limit: Optional[int],
) -> None:
    """Convert all matching blobs under a GCS prefix to PDFs."""
    bucket_name, prefix = _parse_gcs_uri(uri)

    client = storage.Client()
    bucket = client.bucket(bucket_name)

    logger.info("Scanning gs://%s/%s  (suffix=%s) …", bucket_name, prefix, suffix)
    blobs = _list_blobs(bucket, prefix, suffix)

    if not blobs:
        logger.warning("No blobs found matching gs://%s/%s**%s", bucket_name, prefix, suffix)
        return

    logger.info("Found %d blob(s) to convert.", len(blobs))

    if limit:
        blobs = blobs[:limit]
        logger.info("Limiting to first %d file(s).", limit)

    succeeded = 0
    failed = 0

    for blob in tqdm(blobs, desc="Converting", unit="file"):
        ok = _convert_blob(blob, output_dir)
        if ok:
            succeeded += 1
        else:
            failed += 1

    logger.info(
        "Done. Converted: %d  |  Failed: %d  |  Output dir: %s",
        succeeded, failed, output_dir,
    )

    if failed:
        sys.exit(1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert base64-encoded GCS files to PDF.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "gcs_path",
        help=(
            "GCS URI of a single file (gs://bucket/path/file.txt) "
            "or a folder prefix (gs://bucket/path/folder/)."
        ),
    )
    parser.add_argument(
        "--output", "-o",
        default="./converted_pdfs",
        help="Local directory to write PDFs into (default: ./converted_pdfs).",
    )
    parser.add_argument(
        "--suffix",
        default=".txt",
        help="Blob name suffix to match when processing a folder (default: .txt).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of files to convert (folder mode only).",
    )
    parser.add_argument(
        "--force-folder",
        action="store_true",
        help="Treat the GCS path as a folder prefix even if it looks like a file.",
    )
    return parser


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, blob_path = _parse_gcs_uri(args.gcs_path)
    is_folder = args.force_folder or _is_folder_uri(args.gcs_path, blob_path)

    if is_folder:
        convert_folder(args.gcs_path, output_dir, args.suffix, args.limit)
    else:
        convert_single(args.gcs_path, output_dir)


if __name__ == "__main__":
    main()
