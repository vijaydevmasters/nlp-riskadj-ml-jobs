"""
HCC Code Mapper — Hybrid Search and Family Expansion

Provides:
  1. Hybrid search — keyword + semantic + RRF fusion on HCC_DX_EMBEDDING.
  2. Batch hybrid search — all spans in a single Vertex AI call + LATERAL JOINs.
  3. Hierarchical family expansion — broadens from most-specific prefix outward.
  4. HCCCodeMapper class — wraps the above with a single lifecycle.

NOTE — Span enhancement (abbreviation expansion, colloquial → scientific term
conversion) is performed UPSTREAM in Node 3 (hcc_extract_diagnosis_spans_node)
as part of the LangGraph pipeline.  The enhanced_text arrives here already
prepared; this module only handles search and family expansion.

IMPORTANT — Coordinates:
  The original span text and its word-level coordinates (start_word_idx,
  end_word_idx, coordinates, word_bboxes) are NEVER modified here.
  The enhanced_text is used ONLY as the search query.
  The original span_text is preserved for PDF highlighting / audit trail.

The mapper is the search backend for the HCC inference LangGraph.

EMBEDDING STRATEGY:
  The inference pipeline calls a Vertex AI endpoint (ModernBERT deployed on
  a g2-standard-14 with L4 GPU) for embeddings.  All spans for a chart are
  sent in a single batched request — the GPU processes them in one forward
  pass, which is far faster than N individual in-process PyTorch calls.
  The bulk-loading script (load_hcc_records.py) still uses a local model.
"""

import logging
import os
import tempfile
from typing import Dict, List, Optional, Tuple

import google.auth
from google.auth.transport.requests import AuthorizedSession, Request

from config import SOLUTION_V2_CONFIG as CFG
from cloudsql_connector import create_connection


# ─────────────────────────────────────────────────────────────────────────────
# GCS model download helper (used by load_hcc_records.py for bulk loading)
# ─────────────────────────────────────────────────────────────────────────────

_gcs_model_cache: Dict[str, str] = {}


def _download_model_from_gcs(gcs_uri: str) -> str:
    """
    Download a model directory from GCS to a local temp directory.

    Returns the local path so that AutoTokenizer / AutoModel can load it.
    Results are cached by URI so the download only happens once per process.
    """
    if gcs_uri in _gcs_model_cache:
        return _gcs_model_cache[gcs_uri]

    logger = logging.getLogger(__name__)
    from google.cloud import storage as gcs

    if not gcs_uri.startswith("gs://"):
        raise ValueError(f"Expected a gs:// URI, got: {gcs_uri}")

    without_scheme = gcs_uri[len("gs://"):]
    bucket_name, _, blob_prefix = without_scheme.partition("/")

    client = gcs.Client()
    bucket = client.bucket(bucket_name)
    blobs = list(client.list_blobs(bucket_name, prefix=blob_prefix))

    if not blobs:
        raise FileNotFoundError(
            f"No files found in GCS at {gcs_uri}. "
            "Check that the bucket and prefix are correct and that the service "
            "account has Storage Object Viewer permissions."
        )

    local_dir = tempfile.mkdtemp(prefix="hcc_model_")
    logger.info(f"Downloading model from {gcs_uri} → {local_dir} ({len(blobs)} files)…")

    for blob in blobs:
        relative_path = blob.name[len(blob_prefix):].lstrip("/")
        if not relative_path:
            continue
        dest = os.path.join(local_dir, relative_path)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        blob.download_to_filename(dest)

    logger.info(f"Model download complete: {local_dir}")
    _gcs_model_cache[gcs_uri] = local_dir
    return local_dir


# ─────────────────────────────────────────────────────────────────────────────
# Vertex AI Embedding Client
# ─────────────────────────────────────────────────────────────────────────────

class VertexAIEmbedder:
    """
    Encodes query texts into normalized embedding vectors via a Vertex AI
    endpoint.  All texts for a chart are sent in a single batched HTTP
    request so the endpoint's GPU processes them in one forward pass.

    Expected endpoint request / response format (standard Vertex AI predict):

      Request:
        {"instances": [{"text": "span 1"}, {"text": "span 2"}, ...]}

      Response:
        {"predictions": [[0.021, -0.043, ...], [0.018, 0.091, ...], ...]}
    """

    def __init__(self):
        self._endpoint_url: Optional[str] = None
        self._session: Optional[AuthorizedSession] = None
        self._project: Optional[str] = None
        self._region: Optional[str] = None
        self._endpoint_id: Optional[str] = None

    def initialize(self) -> bool:
        logger = logging.getLogger(__name__)
        try:
            if not CFG.VERTEX_EMBEDDING_ENDPOINT_ID:
                raise RuntimeError(
                    "CFG.VERTEX_EMBEDDING_ENDPOINT_ID is not set. "
                    "Set it in config.py or via the VERTEX_EMBEDDING_ENDPOINT_ID env var."
                )

            credentials, default_project = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
            self._project = CFG.VERTEX_EMBEDDING_PROJECT or default_project
            self._region = CFG.VERTEX_EMBEDDING_REGION
            self._endpoint_id = CFG.VERTEX_EMBEDDING_ENDPOINT_ID

            self._endpoint_url = (
                f"https://{self._region}-aiplatform.googleapis.com/v1/"
                f"projects/{self._project}/locations/{self._region}/"
                f"endpoints/{self._endpoint_id}:predict"
            )
            self._session = AuthorizedSession(credentials)

            logger.info(
                f"VertexAI embedder ready — endpoint: {self._endpoint_id} "
                f"(project={self._project}, region={self._region})"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to initialize VertexAI embedder: {e}")
            return False

    @property
    def endpoint_url(self) -> Optional[str]:
        return self._endpoint_url

    def encode(self, text: str) -> str:
        """Single text → pgvector-compatible string (backward compatibility)."""
        return self.encode_batch([text])[0]

    def encode_batch(self, texts: List[str]) -> List[str]:
        """
        Batch of texts → list of pgvector-compatible strings '[x1,x2,...,xN]'.

        Sends all texts in a single HTTP request to the Vertex AI endpoint.
        The endpoint's GPU processes them in one forward pass.
        """
        logger = logging.getLogger(__name__)
        if not texts:
            return []

        payload = {
            "instances": [{"text": t} for t in texts]
        }

        resp = self._session.post(
            self._endpoint_url,
            json=payload,
            timeout=120,
        )
        resp.raise_for_status()

        predictions = resp.json()["predictions"]

        if len(predictions) != len(texts):
            raise RuntimeError(
                f"Vertex AI returned {len(predictions)} embeddings "
                f"for {len(texts)} texts"
            )

        results = []
        for emb in predictions:
            results.append('[' + ','.join(str(float(x)) for x in emb) + ']')

        logger.debug(f"Batch-encoded {len(texts)} texts via Vertex AI endpoint")
        return results


# ─────────────────────────────────────────────────────────────────────────────
# Shared singleton — created once at process startup, reused across requests
# ─────────────────────────────────────────────────────────────────────────────

_shared_embedder: Optional[VertexAIEmbedder] = None


def initialize_shared_embedder() -> bool:
    """
    Create the Vertex AI embedding client once and store as a process-level
    singleton.

    Call this from your FastAPI lifespan (or any once-per-process startup hook).
    After this returns True every HCCCodeMapper.initialize() call will reuse
    the already-created client instead of creating a new one.
    """
    global _shared_embedder
    logger = logging.getLogger(__name__)
    if _shared_embedder is not None:
        logger.info("Shared VertexAI embedder already initialized — skipping.")
        return True
    embedder = VertexAIEmbedder()
    if embedder.initialize():
        _shared_embedder = embedder
        logger.info(
            "Shared VertexAI embedder created and cached for the "
            "lifetime of this process."
        )
        return True
    logger.error("Failed to initialize shared VertexAI embedder.")
    return False


def get_shared_embedder() -> Optional[VertexAIEmbedder]:
    """Return the process-level embedder, or None if not yet initialized."""
    return _shared_embedder


# ─────────────────────────────────────────────────────────────────────────────
# HCC Code Mapper (main class)
# ─────────────────────────────────────────────────────────────────────────────

class HCCCodeMapper:
    """
    Hybrid search + family expansion for HCC DX codes.

    Span enhancement (abbreviations, colloquial terms) is performed upstream
    in Node 3 of the LangGraph pipeline. By the time search() is called the
    query text is already in its final scientific form.

    Coordinates are NEVER modified — the original span_text is preserved for
    PDF highlighting and audit trail.

    Usage (single):
        mapper = HCCCodeMapper()
        mapper.initialize()
        results = mapper.search("Chronic Kidney Disease Stage 3")
        mapper.close()

    Usage (batch — preferred for the pipeline):
        mapper = HCCCodeMapper()
        mapper.initialize()
        all_results = mapper.batch_search(
            ["Type 2 diabetes", "CKD Stage 3", "Hypertension"],
            top_k=5, pjt_id="HIX",
        )
        mapper.close()
    """

    def __init__(self):
        self.embedder: Optional[VertexAIEmbedder] = None
        self.connection = None
        self._initialized = False

    def initialize(self) -> bool:
        logger = logging.getLogger(__name__)
        try:
            shared = get_shared_embedder()
            if shared is not None:
                self.embedder = shared
                logger.info("HCCCodeMapper: reusing shared VertexAI embedder.")
            else:
                logger.warning(
                    "HCCCodeMapper: shared embedder not found — creating a new "
                    "VertexAI embedder. Call initialize_shared_embedder() at "
                    "startup to avoid this."
                )
                self.embedder = VertexAIEmbedder()
                if not self.embedder.initialize():
                    raise RuntimeError(
                        "Failed to initialize VertexAI embedder. "
                        "Check that VERTEX_EMBEDDING_ENDPOINT_ID is set and "
                        "that GCP credentials are configured."
                    )

            self.connection = create_connection()
            logger.info(
                f"Connected to {CFG.PG_DATABASE} via Cloud SQL Connector "
                f"({CFG.PG_INSTANCE_CONNECTION_NAME})"
            )
            self._initialized = True
            return True
        except Exception as e:
            logger.error(f"HCCCodeMapper initialization failed: {e}", exc_info=True)
            raise RuntimeError(f"HCCCodeMapper initialization failed: {e}") from e

    def initialize_db_only(self) -> bool:
        """
        Initialize only the database connection — no embedding client.

        Use this when only get_family_codes() is needed (e.g. the LLM-judge
        node), so no Vertex AI credentials are resolved unnecessarily.
        """
        logger = logging.getLogger(__name__)
        try:
            self.connection = create_connection()
            logger.info(
                f"Connected to {CFG.PG_DATABASE} via Cloud SQL Connector "
                f"({CFG.PG_INSTANCE_CONNECTION_NAME}) (DB-only)"
            )
            self._initialized = True
            return True
        except Exception as e:
            logger.error(f"HCCCodeMapper (DB-only) initialization failed: {e}", exc_info=True)
            raise RuntimeError(f"HCCCodeMapper (DB-only) initialization failed: {e}") from e

    def close(self):
        if self.connection:
            self.connection.close()
            self.connection = None
        self._initialized = False

    # ── Single hybrid search (backward-compatible) ────────────────────────

    def search(
        self,
        query_text: str,
        top_k: int = CFG.SEARCH_TOP_K,
        pjt_id: Optional[str] = None,
    ) -> List[Dict]:
        """
        Run hybrid search (keyword + semantic + RRF) for a single query.

        For pipeline use prefer batch_search() which amortises the Vertex AI
        and DB round-trip cost across all spans.
        """
        results = self.batch_search([query_text], top_k=top_k, pjt_id=pjt_id)
        return results[0] if results else []

    # ── Batched hybrid search ─────────────────────────────────────────────

    def batch_search(
        self,
        query_texts: List[str],
        top_k: int = CFG.SEARCH_TOP_K,
        pjt_id: Optional[str] = None,
    ) -> List[List[Dict]]:
        """
        Run hybrid search for ALL query texts, automatically chunking large
        inputs to stay within Vertex AI payload limits and keep SQL fast.

        Chunk size is controlled by CFG.SEARCH_CHUNK_SIZE (default 512).
        For inputs within that limit the path is a single Vertex AI call +
        two SQL queries.  For larger inputs the work is transparently split
        into sequential chunks whose results are merged in order.

        Returns a list of result lists, one per input query text.
        """
        if not self._initialized:
            raise RuntimeError("HCCCodeMapper not initialized")
        if not query_texts:
            return []

        chunk_size = CFG.SEARCH_CHUNK_SIZE

        if len(query_texts) <= chunk_size:
            return self._batch_search_chunk(query_texts, top_k, pjt_id)

        logger = logging.getLogger(__name__)
        all_results: List[List[Dict]] = []
        total_chunks = (len(query_texts) + chunk_size - 1) // chunk_size

        for offset in range(0, len(query_texts), chunk_size):
            chunk = query_texts[offset: offset + chunk_size]
            logger.info(
                f"  batch_search chunk {offset // chunk_size + 1}"
                f"/{total_chunks} ({len(chunk)} spans)"
            )
            all_results.extend(
                self._batch_search_chunk(chunk, top_k, pjt_id)
            )

        return all_results

    def _batch_search_chunk(
        self,
        query_texts: List[str],
        top_k: int,
        pjt_id: Optional[str],
    ) -> List[List[Dict]]:
        """Execute hybrid search for a single chunk (≤ _SEARCH_CHUNK_SIZE)."""
        logger = logging.getLogger(__name__)
        pjt_id = (pjt_id or CFG.PJT_ID).upper()
        schema = CFG.PG_SCHEMA
        table = CFG.TABLE_NAME
        rrf_k = CFG.HYBRID_RRF_K
        fetch_k = top_k * 2
        n = len(query_texts)

        # ── Step 1: Batch encode via Vertex AI ────────────────────────────
        query_vecs = self.embedder.encode_batch(query_texts)
        logger.debug(f"Batch-encoded {n} queries via Vertex AI")

        cursor = self.connection.cursor()

        # ── Step 2: Batch keyword search (one LATERAL JOIN) ───────────────
        kw_values = ', '.join(['(%s::int, %s::text)'] * n)
        kw_params: list = []
        for i, text in enumerate(query_texts):
            kw_params.extend([i, text])
        kw_params.extend([pjt_id, fetch_k])

        cursor.execute(f"""
            SELECT q.span_idx, d.DX_CD, d.DX_DSC, d.PJT_ID
            FROM (VALUES {kw_values}) AS q(span_idx, query_text)
            CROSS JOIN LATERAL (
                SELECT DX_CD, DX_DSC, PJT_ID
                FROM {schema}.{table}
                WHERE SRCH_TXT @@ plainto_tsquery('english', q.query_text)
                  AND PJT_ID = %s
                ORDER BY ts_rank(
                    SRCH_TXT, plainto_tsquery('english', q.query_text)
                ) DESC
                LIMIT %s
            ) AS d
            ORDER BY q.span_idx;
        """, kw_params)
        kw_rows = cursor.fetchall()

        # ── Step 3: Batch semantic search (one LATERAL JOIN) ──────────────
        sem_values = ', '.join(['(%s::int, %s::vector)'] * n)
        sem_params: list = []
        for i, vec in enumerate(query_vecs):
            sem_params.extend([i, vec])
        sem_params.extend([pjt_id, fetch_k])

        cursor.execute(f"""
            SELECT q.span_idx, d.DX_CD, d.DX_DSC, d.PJT_ID,
                   1 - (d.EMBEDDING_VECTOR_VAL <=> q.emb) AS similarity
            FROM (VALUES {sem_values}) AS q(span_idx, emb)
            CROSS JOIN LATERAL (
                SELECT DX_CD, DX_DSC, PJT_ID, EMBEDDING_VECTOR_VAL
                FROM {schema}.{table}
                WHERE PJT_ID = %s
                ORDER BY EMBEDDING_VECTOR_VAL <=> q.emb
                LIMIT %s
            ) AS d
            ORDER BY q.span_idx;
        """, sem_params)
        sem_rows = cursor.fetchall()

        cursor.close()

        # ── Step 4: RRF fusion per query ──────────────────────────────────
        return self._rrf_fuse(
            n, kw_rows, sem_rows, pjt_id, rrf_k, fetch_k, top_k,
        )

    @staticmethod
    def _rrf_fuse(
        n: int,
        kw_rows: list,
        sem_rows: list,
        pjt_id: str,
        rrf_k: int,
        fetch_k: int,
        top_k: int,
    ) -> List[List[Dict]]:
        """Reciprocal Rank Fusion per span across keyword + semantic results."""
        default_rank = fetch_k + 1

        kw_by_span: Dict[int, list] = {}
        for row in kw_rows:
            kw_by_span.setdefault(row[0], []).append(row)

        sem_by_span: Dict[int, list] = {}
        for row in sem_rows:
            sem_by_span.setdefault(row[0], []).append(row)

        all_results: List[List[Dict]] = []
        for i in range(n):
            kw_span = kw_by_span.get(i, [])
            sem_span = sem_by_span.get(i, [])

            # kw row: (span_idx, DX_CD, DX_DSC, PJT_ID)
            kw_ranks = {
                r[1]: (pos + 1, r[2], r[3])
                for pos, r in enumerate(kw_span)
            }
            # sem row: (span_idx, DX_CD, DX_DSC, PJT_ID, similarity)
            sem_ranks = {
                r[1]: (pos + 1, r[2], r[3], float(r[4]))
                for pos, r in enumerate(sem_span)
            }

            all_codes = set(kw_ranks) | set(sem_ranks)

            fused = []
            for code in all_codes:
                kw_rank = kw_ranks[code][0] if code in kw_ranks else default_rank
                sem_rank = sem_ranks[code][0] if code in sem_ranks else default_rank
                rrf_score = (
                    CFG.RRF_KEYWORD_WEIGHT / (rrf_k + kw_rank)
                    + CFG.RRF_SEMANTIC_WEIGHT / (rrf_k + sem_rank)
                )

                if code in sem_ranks:
                    dx_dsc = sem_ranks[code][1]
                    pjt_id_val = sem_ranks[code][2]
                    sim = sem_ranks[code][3]
                else:
                    dx_dsc = kw_ranks[code][1]
                    pjt_id_val = kw_ranks[code][2]
                    sim = 0.0

                fused.append({
                    "dx_cd": code,
                    "dx_dsc": dx_dsc,
                    "pjt_id": pjt_id_val,
                    "keyword_rank": kw_rank if kw_rank != default_rank else None,
                    "semantic_rank": sem_rank if sem_rank != default_rank else None,
                    "semantic_score": round(sim, 6),
                    "rrf_score": round(rrf_score, 6),
                })

            fused.sort(key=lambda x: x["rrf_score"], reverse=True)
            all_results.append(fused[:top_k])

        return all_results

    # ── Hierarchical family expansion ────────────────────────────────────

    def get_family_codes(
        self,
        dx_cd: str,
        max_codes: int = CFG.FAMILY_MAX_CODES,
        pjt_id: Optional[str] = None,
    ) -> List[Dict]:
        """
        Expand a DX code into its ICD-10 family, starting from the most
        specific prefix and broadening until *max_codes* is reached.
        Scoped to *pjt_id* ("MA" or "HIX").  Falls back to CFG.PJT_ID when
        *pjt_id* is not supplied.

        For I70231 the expansion order is:
            1.  I7023%   (siblings at 4-char subcategory)
            2.  I702%    (siblings at 3-char + 1 subcategory)
            3.  I70%     (full 3-char category)

        Already-seen codes (including the input code itself) are deduplicated
        across tiers so the budget is spent efficiently.

        Returns list of dicts: [{dx_cd, dx_dsc}, ...]
        """
        if not self._initialized:
            raise RuntimeError("HCCCodeMapper not initialized")

        code = dx_cd.replace(".", "")
        prefixes = []
        for length in range(len(code) - 1, 2, -1):
            prefixes.append(code[:length])
        if len(code) >= 3 and code[:3] not in prefixes:
            prefixes.append(code[:3])

        schema = CFG.PG_SCHEMA
        table = CFG.TABLE_NAME
        pjt_id = (pjt_id or CFG.PJT_ID).upper()
        cursor = self.connection.cursor()

        collected: Dict[str, str] = {}

        for prefix in prefixes:
            if len(collected) >= max_codes:
                break

            cursor.execute(f"""
                SELECT DX_CD, DX_DSC
                FROM {schema}.{table}
                WHERE DX_CD LIKE %s
                  AND PJT_ID = %s
                ORDER BY DX_CD
            """, (prefix + '%', pjt_id))

            for row in cursor.fetchall():
                if row[0] == dx_cd:
                    continue
                if row[0] not in collected:
                    collected[row[0]] = row[1]
                    if len(collected) >= max_codes:
                        break

        cursor.close()
        return [{"dx_cd": k, "dx_dsc": v} for k, v in collected.items()]

    def batch_get_family_codes(
        self,
        dx_codes: List[str],
        max_codes: int = CFG.FAMILY_MAX_CODES,
        pjt_id: Optional[str] = None,
    ) -> Dict[str, List[Dict]]:
        """
        Batch-fetch family codes for many DX codes in a single SQL round-trip.

        Builds a (source_dx, prefix_len, prefix) VALUES table and JOINs it
        against the HCC table once.  Tier priority (most-specific prefix first)
        and the per-code *max_codes* budget are applied in Python after fetch.

        Returns ``{dx_cd: [{dx_cd, dx_dsc}, ...]}`` — same shape as
        get_family_codes() but for all input codes at once.
        """
        if not self._initialized:
            raise RuntimeError("HCCCodeMapper not initialized")
        if not dx_codes:
            return {}

        pjt_id = (pjt_id or CFG.PJT_ID).upper()
        schema = CFG.PG_SCHEMA
        table = CFG.TABLE_NAME

        value_tuples: list = []
        for raw_code in dict.fromkeys(dx_codes):
            code = raw_code.replace(".", "")
            prefixes: list = []
            for length in range(len(code) - 1, 2, -1):
                prefixes.append(code[:length])
            if len(code) >= 3 and code[:3] not in prefixes:
                prefixes.append(code[:3])
            for pfx in prefixes:
                value_tuples.append((code, len(pfx), pfx))

        if not value_tuples:
            return {}

        placeholders = ", ".join(["(%s, %s::int, %s)"] * len(value_tuples))
        params: list = []
        for src, plen, pfx in value_tuples:
            params.extend([src, plen, pfx])
        params.append(pjt_id)

        cursor = self.connection.cursor()
        cursor.execute(f"""
            SELECT p.source_dx, p.prefix_len, d.DX_CD, d.DX_DSC
            FROM (VALUES {placeholders}) AS p(source_dx, prefix_len, prefix)
            JOIN {schema}.{table} d
              ON d.DX_CD LIKE p.prefix || '%%'
              AND d.PJT_ID = %s
              AND d.DX_CD != p.source_dx
            ORDER BY p.source_dx, p.prefix_len DESC, d.DX_CD
        """, params)
        rows = cursor.fetchall()
        cursor.close()

        collected: Dict[str, Dict[str, str]] = {}
        for source_dx, _prefix_len, dx_cd, dx_dsc in rows:
            if source_dx not in collected:
                collected[source_dx] = {}
            bucket = collected[source_dx]
            if len(bucket) < max_codes and dx_cd not in bucket:
                bucket[dx_cd] = dx_dsc

        return {
            code: [{"dx_cd": k, "dx_dsc": v} for k, v in families.items()]
            for code, families in collected.items()
        }
