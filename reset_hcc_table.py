"""
Reset HCC_DX_EMBEDDING Table — Clean Slate

Deletes ALL records from riskadj.HCC_DX_EMBEDDING and verifies the table
is empty before the full reload with new model embeddings.

Typical usage after swapping the Vertex AI embedding model:

    Step 1 — Wipe table:
        python reset_hcc_table.py

    Step 2 — Verify Cloud SQL connectivity and embedding model:
        python test_cloudsql_load.py

    Step 3 — Reload all records with new embeddings:
        python load_hcc_records.py --csv data/hix_data.csv --pjt-id HIX

Safety: requires explicit confirmation before deleting any data.
"""

import logging
import sys

from config import SOLUTION_V2_CONFIG as CFG
from cloudsql_connector import create_connection


def reset_table(skip_confirm: bool = False) -> bool:
    logger = logging.getLogger(__name__)
    schema = CFG.PG_SCHEMA
    table  = CFG.TABLE_NAME
    fqn    = f"{schema}.{table}"
    conn   = None

    try:
        # ── 1. Connect ───────────────────────────────────────────────────────
        logger.info(
            f"Connecting to {CFG.PG_DATABASE} via Cloud SQL Connector "
            f"({CFG.PG_INSTANCE_CONNECTION_NAME}) ..."
        )
        conn = create_connection()
        cur  = conn.cursor()
        logger.info("Connected successfully")

        # ── 2. Show current state ────────────────────────────────────────────
        cur.execute(f"SELECT COUNT(*) FROM {fqn};")
        total = cur.fetchone()[0]
        logger.info(f"Current row count in {fqn}: {total:,}")

        cur.execute(f"SELECT PJT_ID, COUNT(*) FROM {fqn} GROUP BY PJT_ID ORDER BY PJT_ID;")
        by_pjt = cur.fetchall()
        if by_pjt:
            logger.info("Breakdown by PJT_ID:")
            for pjt_id, cnt in by_pjt:
                logger.info(f"  {pjt_id}: {cnt:,} records")

        if total == 0:
            logger.info("Table is already empty — nothing to delete.")
            cur.close()
            return True

        # ── 3. Confirm ───────────────────────────────────────────────────────
        if not skip_confirm:
            print(f"\nThis will permanently delete ALL {total:,} rows from {fqn}.")
            print("This cannot be undone. Type 'yes' to continue: ", end="", flush=True)
            answer = input().strip().lower()
            if answer != "yes":
                print("Aborted — no changes made.")
                cur.close()
                return False

        # ── 4. Delete all records ────────────────────────────────────────────
        logger.info(f"\nDeleting all {total:,} records from {fqn} ...")
        cur.execute(f"DELETE FROM {fqn};")
        deleted = cur.rowcount
        conn.commit()
        logger.info(f"Deleted {deleted:,} rows — committed")

        # ── 5. Verify empty ──────────────────────────────────────────────────
        cur.execute(f"SELECT COUNT(*) FROM {fqn};")
        remaining = cur.fetchone()[0]

        if remaining == 0:
            logger.info(f"Verified: {fqn} is empty")
        else:
            logger.error(f"Expected 0 rows after delete but {remaining:,} remain — check for errors")
            cur.close()
            return False

        cur.close()
        return True

    except Exception as e:
        logger.error(f"Reset failed: {e}")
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
    print("HCC_DX_EMBEDDING — Full Table Reset (Clean Slate)")
    print("=" * 70)
    print(f"Instance:  {CFG.PG_INSTANCE_CONNECTION_NAME}")
    print(f"Database:  {CFG.PG_DATABASE}")
    print(f"Table:     {CFG.PG_SCHEMA}.{CFG.TABLE_NAME}")
    print("=" * 70)

    ok = reset_table()

    if ok:
        print("\n" + "=" * 70)
        print("TABLE RESET COMPLETE")
        print("=" * 70)
        print("\nNext steps:")
        print("  1. Verify connectivity + new embeddings work:")
        print("       python test_cloudsql_load.py")
        print("  2. Reload all records with new model embeddings:")
        print(f"       python load_hcc_records.py --csv {CFG.HCC_CSV_PATH} --pjt-id HIX")
    else:
        print("\n" + "=" * 70)
        print("TABLE RESET FAILED — see logs above")
        print("=" * 70)

    return ok


if __name__ == "__main__":
    try:
        ok = main()
        sys.exit(0 if ok else 1)
    except KeyboardInterrupt:
        print("\nInterrupted")
        sys.exit(1)
