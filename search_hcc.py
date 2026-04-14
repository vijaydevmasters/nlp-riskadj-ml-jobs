"""
HCC Diagnosis Code Search — Keyword, Semantic, and Hybrid

Queries the medical_coding.HCC_DX_EMBEDDING table using three strategies:

  1. KEYWORD  — Full-text search via GIN/tsvector index (SRCH_TXT).
                Best for exact medical terms, code fragments, abbreviations.

  2. SEMANTIC — Vector cosine similarity via HNSW index (EMBEDDING_VECTOR_VAL).
                Best for conceptual/paraphrase queries (e.g. "sugar disease" → diabetes).

  3. HYBRID   — Reciprocal Rank Fusion (RRF) of keyword + semantic result lists.
                Combines strengths of both; generally most robust.

All queries are scoped to the configured PJT_ID (HIX or MA) so that
HIX and MA records never cross-contaminate search results.

================================================================================
RRF Formula:
    score(d) = Σ  1 / (k + rank_i(d))
    where k = HYBRID_RRF_K (default 60), rank_i is the rank in each result list.
================================================================================

Usage:
    # Interactive mode (prompts for queries):
    python -m search_hcc

    # Single query (defaults to HIX):
    python -m search_hcc --query "diabetes mellitus"

    # Search MA records:
    python -m search_hcc --query "diabetes mellitus" --pjt-id MA

    # Choose search mode:
    python -m search_hcc --query "heart failure" --mode hybrid
    python -m search_hcc --query "heart failure" --mode semantic

    # Control number of results:
    python -m search_hcc --query "renal disease" --top-k 5
"""

import argparse
import logging
import sys
import textwrap
from typing import List, Dict, Optional

import numpy as np
import psycopg2
import torch
from transformers import AutoTokenizer, AutoModel

from config import SOLUTION_V2_CONFIG as CFG


# ──────────────────────────────────────────────────────────────────────────────
# Embedding
# ──────────────────────────────────────────────────────────────────────────────

class QueryEmbedder:
    """Encodes a query string into a normalized 768-dim vector."""

    def __init__(self):
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def initialize(self) -> bool:
        logger = logging.getLogger(__name__)
        try:
            import transformers
            transformers.logging.set_verbosity_error()

            logger.info(f"Loading {CFG.EMBEDDING_MODEL} for query encoding...")
            self.tokenizer = AutoTokenizer.from_pretrained(CFG.EMBEDDING_MODEL)
            self.model = AutoModel.from_pretrained(CFG.EMBEDDING_MODEL)

            transformers.logging.set_verbosity_warning()

            self.model.to(self.device)
            self.model.eval()
            logger.info(f"Query encoder ready on {self.device.upper()}")
            return True
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            return False

    @torch.no_grad()
    def encode(self, text: str) -> str:
        """Returns pgvector-compatible string '[x1,x2,...,xN]'."""
        encoded = self.tokenizer(
            [text],
            padding=True,
            truncation=True,
            max_length=CFG.EMBEDDING_MAX_LENGTH,
            return_tensors="pt"
        ).to(self.device)

        output = self.model(**encoded)
        token_emb = output.last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
        embedding = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        embedding = torch.nn.functional.normalize(embedding, p=2, dim=1)
        vec = embedding[0].cpu().numpy()
        return '[' + ','.join(str(float(x)) for x in vec) + ']'


# ──────────────────────────────────────────────────────────────────────────────
# Search functions
# ──────────────────────────────────────────────────────────────────────────────

def search_keyword(cursor, query: str, schema: str, table: str, top_k: int, pjt_id: str = CFG.PJT_ID) -> List[Dict]:
    """
    Full-text keyword search using the GIN tsvector index on SRCH_TXT.
    Ranks results by ts_rank (term frequency in document).
    Scoped to the given PJT_ID (HIX or MA).
    """
    sql = f"""
        SELECT
            DX_CD,
            DX_DSC,
            PJT_ID,
            ts_rank(SRCH_TXT, plainto_tsquery('english', %s)) AS score
        FROM {schema}.{table}
        WHERE SRCH_TXT @@ plainto_tsquery('english', %s)
          AND PJT_ID = %s
        ORDER BY score DESC
        LIMIT %s;
    """
    cursor.execute(sql, (query, query, pjt_id, top_k))
    rows = cursor.fetchall()
    return [
        {"rank": i + 1, "dx_cd": r[0], "dx_dsc": r[1], "pjt_id": r[2], "score": round(float(r[3]), 6)}
        for i, r in enumerate(rows)
    ]


def search_semantic(cursor, query_vec: str, schema: str, table: str, top_k: int, pjt_id: str = CFG.PJT_ID) -> List[Dict]:
    """
    Vector cosine similarity search using the HNSW index on EMBEDDING_VECTOR_VAL.
    Distance (<=>): 0 = identical, 2 = opposite. Converted to similarity = 1 - distance.
    Scoped to the given PJT_ID (HIX or MA).
    """
    sql = f"""
        SELECT
            DX_CD,
            DX_DSC,
            PJT_ID,
            1 - (EMBEDDING_VECTOR_VAL <=> %s::vector) AS similarity
        FROM {schema}.{table}
        WHERE PJT_ID = %s
        ORDER BY EMBEDDING_VECTOR_VAL <=> %s::vector
        LIMIT %s;
    """
    cursor.execute(sql, (query_vec, pjt_id, query_vec, top_k))
    rows = cursor.fetchall()
    return [
        {"rank": i + 1, "dx_cd": r[0], "dx_dsc": r[1], "pjt_id": r[2], "score": round(float(r[3]), 6)}
        for i, r in enumerate(rows)
    ]


def search_hybrid(
    cursor,
    query: str,
    query_vec: str,
    schema: str,
    table: str,
    top_k: int,
    rrf_k: int = CFG.HYBRID_RRF_K,
    pjt_id: str = CFG.PJT_ID
) -> List[Dict]:
    """
    Hybrid search via Reciprocal Rank Fusion (RRF).
    Scoped to the given PJT_ID (HIX or MA).

    Fetches 2*top_k candidates from both keyword and semantic search,
    then fuses their ranked lists using:
        rrf_score(d) = 1/(rrf_k + keyword_rank) + 1/(rrf_k + semantic_rank)
    Documents appearing in only one list are assigned rank = 2*top_k + 1.
    """
    fetch_k = top_k * 2

    # Get keyword candidates — filtered by PJT_ID
    kw_sql = f"""
        SELECT DX_CD, DX_DSC, PJT_ID
        FROM {schema}.{table}
        WHERE SRCH_TXT @@ plainto_tsquery('english', %s)
          AND PJT_ID = %s
        ORDER BY ts_rank(SRCH_TXT, plainto_tsquery('english', %s)) DESC
        LIMIT %s;
    """
    cursor.execute(kw_sql, (query, pjt_id, query, fetch_k))
    kw_rows = cursor.fetchall()

    # Get semantic candidates — filtered by PJT_ID
    sem_sql = f"""
        SELECT DX_CD, DX_DSC, PJT_ID
        FROM {schema}.{table}
        WHERE PJT_ID = %s
        ORDER BY EMBEDDING_VECTOR_VAL <=> %s::vector
        LIMIT %s;
    """
    cursor.execute(sem_sql, (pjt_id, query_vec, fetch_k))
    sem_rows = cursor.fetchall()

    # Build rank maps keyed by DX_CD
    kw_ranks  = {r[0]: (i + 1, r[1], r[2]) for i, r in enumerate(kw_rows)}
    sem_ranks = {r[0]: (i + 1, r[1], r[2]) for i, r in enumerate(sem_rows)}

    # Union of all candidate codes
    all_codes = set(kw_ranks) | set(sem_ranks)
    default_rank = fetch_k + 1

    fused = []
    for code in all_codes:
        kw_rank  = kw_ranks[code][0]  if code in kw_ranks  else default_rank
        sem_rank = sem_ranks[code][0] if code in sem_ranks else default_rank
        rrf_score = 1 / (rrf_k + kw_rank) + 1 / (rrf_k + sem_rank)

        if code in sem_ranks:
            dx_dsc, pjt_id_val = sem_ranks[code][1], sem_ranks[code][2]
        else:
            dx_dsc, pjt_id_val = kw_ranks[code][1], kw_ranks[code][2]

        fused.append({
            "dx_cd": code,
            "dx_dsc": dx_dsc,
            "pjt_id": pjt_id_val,
            "score": rrf_score,
            "kw_rank": kw_rank if kw_rank != default_rank else "-",
            "sem_rank": sem_rank if sem_rank != default_rank else "-",
        })

    fused.sort(key=lambda x: x["score"], reverse=True)
    for i, item in enumerate(fused[:top_k]):
        item["rank"] = i + 1
        item["score"] = round(item["score"], 6)

    return fused[:top_k]


# ──────────────────────────────────────────────────────────────────────────────
# Display
# ──────────────────────────────────────────────────────────────────────────────

def _divider(char: str = "─", width: int = 78) -> str:
    return char * width


def print_results(results: List[Dict], mode: str, query: str):
    mode_labels = {
        "keyword":  "KEYWORD  (GIN tsvector, ts_rank)",
        "semantic": "SEMANTIC (HNSW cosine similarity)",
        "hybrid":   "HYBRID   (Reciprocal Rank Fusion)",
    }
    print(f"\n{_divider('═')}")
    print(f"  Query : \"{query}\"")
    print(f"  Mode  : {mode_labels[mode]}")
    print(f"  Hits  : {len(results)}")
    print(_divider('═'))

    if not results:
        print("  No results found.")
        print(_divider())
        return

    for r in results:
        score_label = f"score={r['score']:.6f}"
        if mode == "hybrid":
            score_label += f"  [kw_rank={r.get('kw_rank','-')}, sem_rank={r.get('sem_rank','-')}]"

        print(f"  #{r['rank']:<3}  {r['dx_cd']:<12}  {score_label}")
        # Wrap long descriptions
        wrapped = textwrap.fill(r["dx_dsc"], width=70, initial_indent="        ", subsequent_indent="        ")
        print(wrapped)

    print(_divider())


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def run_search(
    query: str,
    mode: str = "all",
    top_k: int = CFG.SEARCH_TOP_K,
    pjt_id: str = CFG.PJT_ID,
    embedder: Optional[QueryEmbedder] = None,
    connection=None
):
    """
    Run search for a given query. Mode is one of: keyword, semantic, hybrid, all.
    Results are scoped to the given pjt_id (HIX or MA).
    If embedder/connection are provided they are reused (for interactive loop).
    """
    logger = logging.getLogger(__name__)

    own_connection = connection is None
    if own_connection:
        connection = psycopg2.connect(
            host=CFG.PG_HOST, port=CFG.PG_PORT, database=CFG.PG_DATABASE,
            user=CFG.PG_USER, password=CFG.PG_PASSWORD, connect_timeout=10
        )

    own_embedder = embedder is None
    if own_embedder:
        embedder = QueryEmbedder()
        if not embedder.initialize():
            logger.error("Failed to initialize embedding model.")
            return

    cursor = connection.cursor()
    schema = CFG.PG_SCHEMA
    table  = CFG.TABLE_NAME

    needs_embedding = mode in ("semantic", "hybrid", "all")
    query_vec = embedder.encode(query) if needs_embedding else None

    modes_to_run = ["keyword", "semantic", "hybrid"] if mode == "all" else [mode]

    for m in modes_to_run:
        if m == "keyword":
            results = search_keyword(cursor, query, schema, table, top_k, pjt_id=pjt_id)
        elif m == "semantic":
            results = search_semantic(cursor, query_vec, schema, table, top_k, pjt_id=pjt_id)
        else:
            results = search_hybrid(cursor, query, query_vec, schema, table, top_k, pjt_id=pjt_id)
        print_results(results, m, query)

    cursor.close()
    if own_connection:
        connection.close()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        stream=sys.stdout
    )

    parser = argparse.ArgumentParser(
        description="Search HCC diagnosis codes using keyword, semantic, or hybrid search"
    )
    parser.add_argument("--query", "-q", type=str, default=None,
                        help="Query string (omit for interactive mode)")
    parser.add_argument("--mode", "-m", type=str, default="all",
                        choices=["keyword", "semantic", "hybrid", "all"],
                        help="Search mode (default: all — runs all three)")
    parser.add_argument("--top-k", "-k", type=int, default=CFG.SEARCH_TOP_K,
                        help=f"Number of results to return (default: {CFG.SEARCH_TOP_K})")
    parser.add_argument("--pjt-id", "-t", type=str, default=CFG.PJT_ID,
                        choices=["HIX", "MA"],
                        help=f"Project identifier: HIX or MA (default: {CFG.PJT_ID})")
    args = parser.parse_args()

    print("=" * 78)
    print("  HCC Diagnosis Code Search")
    print(f"  Table  : {CFG.PG_SCHEMA}.{CFG.TABLE_NAME}")
    print(f"  PJT_ID : {args.pjt_id}")
    print(f"  Model  : {CFG.EMBEDDING_MODEL}")
    print(f"  Top-K  : {args.top_k}")
    print("=" * 78)

    # Pre-load model and connection once (reused across interactive queries)
    embedder = QueryEmbedder()
    if not embedder.initialize():
        print("ERROR: Could not load embedding model.")
        sys.exit(1)

    try:
        connection = psycopg2.connect(
            host=CFG.PG_HOST, port=CFG.PG_PORT, database=CFG.PG_DATABASE,
            user=CFG.PG_USER, password=CFG.PG_PASSWORD, connect_timeout=10
        )
        print(f"Connected to {CFG.PG_DATABASE} on {CFG.PG_HOST}:{CFG.PG_PORT}\n")
    except psycopg2.OperationalError as e:
        print(f"ERROR: Could not connect to PostgreSQL: {e}")
        sys.exit(1)

    if args.query:
        # Single query mode
        run_search(args.query, mode=args.mode, top_k=args.top_k, pjt_id=args.pjt_id,
                   embedder=embedder, connection=connection)
    else:
        # Interactive loop
        print("Interactive mode — type a query and press Enter. Type 'quit' to exit.")
        print(f"Mode: {args.mode}  |  PJT_ID: {args.pjt_id}  |  Top-K: {args.top_k}\n")
        while True:
            try:
                query = input("Query> ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                break
            run_search(query, mode=args.mode, top_k=args.top_k, pjt_id=args.pjt_id,
                       embedder=embedder, connection=connection)

    connection.close()
    print("\nDone.")


if __name__ == "__main__":
    main()
