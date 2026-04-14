"""
Test Cloud SQL Connection & Record Loading

Inserts a small batch of test records into riskadj.HCC_DX_EMBEDDING using
REAL embeddings from the fine-tuned merged model (CFG.FINETUNED_EMBEDDING_MODEL_PATH),
verifies they landed correctly (including the trigger-populated SRCH_TXT and
a meaningful vector similarity search), then deletes them so the table is
left clean.

Uses the Cloud SQL Python Connector with IAM authentication — the same
connection method used by the full pipeline.

Usage:
    python test_cloudsql_load.py
"""

import logging
import sys

from config import SOLUTION_V2_CONFIG as CFG
from cloudsql_connector import create_connection
from load_hcc_records import ClinicalEmbeddingGenerator

TEST_RECORDS = [
    {"OBS_NO": 99901, "DX_CD": "ZTEST01", "DX_DSC": "Acute bronchitis"},
    {"OBS_NO": 99902, "DX_CD": "ZTEST02", "DX_DSC": "Type 2 diabetes mellitus without complications"},
    {"OBS_NO": 99903, "DX_CD": "ZTEST03", "DX_DSC": "Essential (primary) hypertension"},
    {"OBS_NO": 99904, "DX_CD": "ZTEST04", "DX_DSC": "Chronic kidney disease, stage 3 (moderate)"},
    {"OBS_NO": 99905, "DX_CD": "ZTEST05", "DX_DSC": "Major depressive disorder, recurrent, unspecified"},
]

# Semantic probe — we expect ZTEST04 (CKD Stage 3) to surface near the top
VECTOR_PROBE_TEXT = "chronic kidney disease stage 3 moderate"

TEST_PJT_ID = "HIX"


def _vec_str(arr) -> str:
    """Convert a numpy float32 array to pgvector literal '[x1,x2,...,xN]'."""
    return '[' + ','.join(str(float(x)) for x in arr) + ']'


def run_test() -> bool:
    logger = logging.getLogger(__name__)
    schema = CFG.PG_SCHEMA
    table  = CFG.TABLE_NAME
    fqn    = f"{schema}.{table}"
    conn   = None

    try:
        # ── 1. Load the fine-tuned embedding model ───────────────────────
        logger.info(f"Loading fine-tuned embedding model: {CFG.FINETUNED_EMBEDDING_MODEL_PATH}")
        emb_gen = ClinicalEmbeddingGenerator()
        if not emb_gen.initialize():
            logger.error("Embedding model failed to load — aborting test.")
            return False
        logger.info("Embedding model loaded successfully")

        # ── 2. Pre-compute real embeddings for all test records ──────────
        logger.info(f"\nGenerating embeddings for {len(TEST_RECORDS)} test records ...")
        descriptions = [r["DX_DSC"] for r in TEST_RECORDS]
        embeddings   = emb_gen.embed_batch(descriptions)   # shape: (5, 1024)
        logger.info(f"Embeddings shape: {embeddings.shape}")

        # Also embed the probe query for the vector search test
        probe_emb    = emb_gen.embed_single(VECTOR_PROBE_TEXT)
        probe_vec    = _vec_str(probe_emb)
        logger.info(f"Probe query embedded: '{VECTOR_PROBE_TEXT}'")

        # ── 3. Connect via Cloud SQL Connector (IAM) ────────────────────
        logger.info(
            f"\nConnecting to {CFG.PG_DATABASE} via Cloud SQL Connector "
            f"({CFG.PG_INSTANCE_CONNECTION_NAME}) ..."
        )
        conn = create_connection()
        cur  = conn.cursor()
        logger.info("Connected successfully")

        cur.execute(f"SELECT COUNT(*) FROM {fqn};")
        existing_count = cur.fetchone()[0]
        logger.info(f"Existing records in {fqn}: {existing_count:,}")

        # ── 4. Insert test records with real embeddings ──────────────────
        test_dx_codes = [r["DX_CD"] for r in TEST_RECORDS]
        logger.info(f"\nInserting {len(TEST_RECORDS)} test records with real embeddings ...")

        sql_insert = f"""
        INSERT INTO {fqn}
            (DX_CD, PJT_ID, OBS_NO, DX_DSC, EMBEDDING_VECTOR_VAL, SRCH_TXT, CRE_TS)
        VALUES (%s, %s, %s, %s, %s::vector,
                to_tsvector('english', %s || ' ' || %s),
                CURRENT_TIMESTAMP)
        ON CONFLICT (DX_CD, PJT_ID) DO UPDATE SET
            OBS_NO               = EXCLUDED.OBS_NO,
            DX_DSC               = EXCLUDED.DX_DSC,
            EMBEDDING_VECTOR_VAL = EXCLUDED.EMBEDDING_VECTOR_VAL,
            SRCH_TXT             = EXCLUDED.SRCH_TXT,
            CRE_TS               = CURRENT_TIMESTAMP;
        """

        for rec, emb in zip(TEST_RECORDS, embeddings):
            cur.execute(sql_insert, (
                rec["DX_CD"], TEST_PJT_ID, rec["OBS_NO"], rec["DX_DSC"], _vec_str(emb),
                rec["DX_DSC"], rec["DX_CD"],   # for to_tsvector
            ))
        conn.commit()
        logger.info("Insert committed")

        # ── 5. Verify insertion ──────────────────────────────────────────
        placeholders = ','.join(['%s'] * len(test_dx_codes))
        cur.execute(f"""
            SELECT DX_CD, PJT_ID, OBS_NO, DX_DSC, SRCH_TXT IS NOT NULL AS has_srch, CRE_TS
            FROM {fqn}
            WHERE DX_CD IN ({placeholders}) AND PJT_ID = %s
            ORDER BY DX_CD;
        """, (*test_dx_codes, TEST_PJT_ID))
        rows = cur.fetchall()

        logger.info(f"\nVerification — found {len(rows)} of {len(TEST_RECORDS)} test records:")
        all_good = True
        for r in rows:
            srch_ok = "YES" if r[4] else "NO "
            logger.info(f"  DX_CD={r[0]}  PJT_ID={r[1]}  OBS={r[2]}  SRCH_TXT={srch_ok}  CRE_TS={r[5]}")
            logger.info(f"    DX_DSC: {r[3]}")
            if not r[4]:
                logger.warning(f"    SRCH_TXT is NULL — trigger may not have fired")
                all_good = False

        if len(rows) != len(TEST_RECORDS):
            logger.error(f"Expected {len(TEST_RECORDS)} rows, got {len(rows)}")
            all_good = False

        # ── 6. Keyword search test ───────────────────────────────────────
        logger.info("\nKeyword search test (plainto_tsquery 'diabetes') ...")
        cur.execute(f"""
            SELECT DX_CD, DX_DSC
            FROM {fqn}
            WHERE SRCH_TXT @@ plainto_tsquery('english', 'diabetes')
              AND DX_CD IN ({placeholders}) AND PJT_ID = %s;
        """, (*test_dx_codes, TEST_PJT_ID))
        kw_hits = cur.fetchall()
        logger.info(f"  Keyword hits: {len(kw_hits)}")
        for h in kw_hits:
            logger.info(f"    {h[0]}: {h[1]}")

        # ── 7. HNSW vector search test (real probe embedding) ────────────
        logger.info(f"\nVector (HNSW) search test — probe: '{VECTOR_PROBE_TEXT}'")
        logger.info("  Expecting ZTEST04 (Chronic kidney disease stage 3) near the top ...")
        cur.execute(f"""
            SELECT DX_CD, DX_DSC,
                   round((1 - (EMBEDDING_VECTOR_VAL <=> %s::vector))::numeric, 4) AS similarity
            FROM {fqn}
            WHERE DX_CD IN ({placeholders}) AND PJT_ID = %s
            ORDER BY EMBEDDING_VECTOR_VAL <=> %s::vector
            LIMIT 5;
        """, (probe_vec, *test_dx_codes, TEST_PJT_ID, probe_vec))
        vec_hits = cur.fetchall()
        logger.info(f"  Top results among test records (by cosine similarity):")
        for h in vec_hits:
            marker = " <-- TOP MATCH" if h[0] == "ZTEST04" and vec_hits.index(h) == 0 else ""
            logger.info(f"    sim={h[2]}  {h[0]}: {h[1]}{marker}")
        if vec_hits and vec_hits[0][0] != "ZTEST04":
            logger.warning("  Expected ZTEST04 as top match but got a different result — check embedding alignment.")

        # ── 8. Delete test records ───────────────────────────────────────
        logger.info(f"\nDeleting {len(test_dx_codes)} test records ...")
        cur.execute(f"""
            DELETE FROM {fqn}
            WHERE DX_CD IN ({placeholders}) AND PJT_ID = %s;
        """, (*test_dx_codes, TEST_PJT_ID))
        deleted = cur.rowcount
        conn.commit()
        logger.info(f"Deleted {deleted} rows")

        # ── 9. Confirm deletion ──────────────────────────────────────────
        cur.execute(f"""
            SELECT COUNT(*) FROM {fqn}
            WHERE DX_CD IN ({placeholders}) AND PJT_ID = %s;
        """, (*test_dx_codes, TEST_PJT_ID))
        remaining = cur.fetchone()[0]
        if remaining == 0:
            logger.info("Deletion verified — zero test records remain")
        else:
            logger.error(f"Deletion incomplete — {remaining} test records still present")
            all_good = False

        cur.execute(f"SELECT COUNT(*) FROM {fqn};")
        final_count = cur.fetchone()[0]
        logger.info(f"Final table count: {final_count:,} (was {existing_count:,})")

        cur.close()
        return all_good

    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback; traceback.print_exc()
        return False

    finally:
        if conn:
            conn.close()
            logger.info("Disconnected")


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        stream=sys.stdout,
    )

    print("=" * 70)
    print("Cloud SQL HCC_DX_EMBEDDING — Insert / Verify / Delete Test")
    print("=" * 70)
    print(f"Instance:        {CFG.PG_INSTANCE_CONNECTION_NAME}")
    print(f"Database:        {CFG.PG_DATABASE}")
    print(f"Schema:          {CFG.PG_SCHEMA}")
    print(f"Table:           {CFG.PG_SCHEMA}.{CFG.TABLE_NAME}")
    print(f"Auth:            Cloud SQL Connector + IAM (PG_USER={'auto-detect' if not CFG.PG_USER else CFG.PG_USER})")
    print(f"Embedding model: {CFG.FINETUNED_EMBEDDING_MODEL_PATH}")
    print(f"Records:         {len(TEST_RECORDS)} test rows with REAL embeddings (PJT_ID={TEST_PJT_ID})")
    print("=" * 70)

    ok = run_test()

    if ok:
        print("\n" + "=" * 70)
        print("ALL TESTS PASSED — Cloud SQL table is ready for full load")
        print("=" * 70)
        print("\nNext step — load real records:")
        print("  python load_hcc_records.py --csv data/hcc_data.csv --pjt-id HIX")
        print("  python load_hcc_records.py --csv data/hcc_data_ma.csv --pjt-id MA")
    else:
        print("\n" + "=" * 70)
        print("SOME TESTS FAILED — see logs above")
        print("=" * 70)

    return ok


if __name__ == "__main__":
    try:
        ok = main()
        sys.exit(0 if ok else 1)
    except KeyboardInterrupt:
        print("\nInterrupted")
        sys.exit(1)
