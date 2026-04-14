"""
Create PostgreSQL Table for HCC Diagnosis Code Embeddings

This script creates the HCC_DX_EMBEDDING table in the medical_coding schema
within the existing medical_codes_db database.

Run this ONCE before loading any data.  The table supports both HIX (Health
Insurance Exchange) and MA (Medicare Advantage) records side-by-side —
the same DX_CD can appear once per PJT_ID.

================================================================================
TABLE: medical_coding.HCC_DX_EMBEDDING
================================================================================
PURPOSE:
    Stores vector embeddings of HCC (Hierarchical Condition Category) diagnosis
    code descriptions, enabling hybrid search (semantic + keyword) to retrieve
    relevant diagnosis codes for HIX and MA risk adjustment.

WHO USES IT:
    - Medical coders searching for diagnosis codes by clinical description
    - Risk adjustment analysts mapping conditions to HCC codes
    - AI/ML systems performing semantic similarity search on DX descriptions
    - HIX (Health Insurance Exchange) compliance workflows
    - MA (Medicare Advantage) compliance workflows

================================================================================
COLUMN DEFINITIONS (Business Terms)
================================================================================
DX_CD               : ICD-10 diagnosis code (e.g., "E1165", "I5022"). The
                      medical diagnosis code in the HCC model.  Part of the
                      composite Primary Key PK = (DX_CD, PJT_ID).
                      Used by: Medical coders, compliance

PJT_ID              : Project identifier — 'HIX' (Health Insurance Exchange)
                      or 'MA' (Medicare Advantage).  Part of the composite
                      Primary Key PK = (DX_CD, PJT_ID).  All search,
                      retrieval, and family-expansion queries are filtered
                      by this column so HIX and MA records never mix.
                      Used by: Multi-system filtering, data governance

OBS_NO              : Observation number from the source HCC dataset. Original
                      row identifier from the CSV.
                      Used by: Data lineage

DX_DSC              : Human-readable description of the diagnosis code. The
                      full clinical text used for embedding and search.
                      Used by: Search, display to reviewers

EMBEDDING_VECTOR_VAL: 1024-dimensional vector representation of DX_DSC generated
                      by BioClinical-ModernBERT-large. Enables semantic
                      similarity search.
                      Used by: AI/ML search engine

SRCH_TXT            : Pre-computed tsvector for full-text search. Optimizes
                      keyword-based search queries. Auto-populated by trigger.
                      Used by: Full-text search engine

CRE_TS              : Timestamp when the record was inserted.
                      Used by: Audit trail, data lineage

================================================================================
INDEXES
================================================================================
HCC_DX_EMBEDDING_pkey  : Composite primary key on (DX_CD, PJT_ID).  PostgreSQL
                          auto-creates a B-tree index that also accelerates
                          family expansion LIKE queries on DX_CD prefix.
idx_hcc_embedding_hnsw  : HNSW index for semantic vector search
idx_hcc_srch_txt        : GIN index for full-text keyword search

================================================================================
TRIGGER
================================================================================
hcc_srch_txt_trigger : Automatically populates SRCH_TXT tsvector column
                       on INSERT or UPDATE by combining DX_DSC and DX_CD
                       for full-text search optimization.

================================================================================
Usage:
    python create_hcc_schema.py \\
        --pg-host localhost \\
        --pg-port 5432 \\
        --pg-user accurisk_user \\
        --pg-password 12345 \\
        --pg-database medical_codes_db \\
        --schema medical_coding
"""

import argparse
import logging
import sys
import psycopg2

from config import SOLUTION_V2_CONFIG as CFG


def drop_hcc_table(
    host: str = CFG.PG_HOST,
    port: int = CFG.PG_PORT,
    database: str = CFG.PG_DATABASE,
    user: str = CFG.PG_USER,
    password: str = CFG.PG_PASSWORD,
    schema: str = CFG.PG_SCHEMA
) -> bool:
    """
    Drop the HCC_DX_EMBEDDING table and its associated trigger function if they exist.

    Returns:
        True if successful, False otherwise
    """
    logger = logging.getLogger(__name__)
    connection = None
    cursor = None

    table = CFG.TABLE_NAME

    try:
        connection = psycopg2.connect(
            host=host, port=port, database=database,
            user=user, password=password, connect_timeout=10
        )
        cursor = connection.cursor()

        logger.info(f"Dropping trigger function {schema}.update_hcc_srch_txt() if exists...")
        cursor.execute(f"""
            DROP FUNCTION IF EXISTS {schema}.update_hcc_srch_txt() CASCADE;
        """)
        connection.commit()
        logger.info("    Done")

        logger.info(f"Dropping table {schema}.{table} if exists...")
        cursor.execute(f"DROP TABLE IF EXISTS {schema}.{table} CASCADE;")
        connection.commit()
        logger.info("    Done")

        return True

    except psycopg2.Error as e:
        logger.error(f"Drop failed: {e}")
        if connection:
            connection.rollback()
        return False

    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()


def create_hcc_table(
    host: str = CFG.PG_HOST,
    port: int = CFG.PG_PORT,
    database: str = CFG.PG_DATABASE,
    user: str = CFG.PG_USER,
    password: str = CFG.PG_PASSWORD,
    schema: str = CFG.PG_SCHEMA
) -> bool:
    """
    Create PostgreSQL table with indexes and triggers for hybrid search
    on HCC diagnosis code embeddings.

    Args:
        host: PostgreSQL host
        port: PostgreSQL port
        database: Database name
        user: Database user
        password: User password
        schema: Schema namespace (must already exist)

    Returns:
        True if successful, False otherwise
    """

    logger = logging.getLogger(__name__)
    connection = None
    cursor = None

    try:
        logger.info(f"Attempting connection to PostgreSQL...")
        logger.info(f"  Host: {host}")
        logger.info(f"  Port: {port}")
        logger.info(f"  Database: {database}")
        logger.info(f"  User: {user}")
        sys.stdout.flush()

        connection = psycopg2.connect(
            host=host,
            port=port,
            database=database,
            user=user,
            password=password,
            connect_timeout=10
        )

        cursor = connection.cursor()
        logger.info("Connected to PostgreSQL successfully!")
        sys.stdout.flush()

        # Verify pgvector extension
        logger.info("\nVerifying pgvector extension...")
        sys.stdout.flush()

        cursor.execute("SELECT 1 FROM pg_extension WHERE extname='vector'")
        result = cursor.fetchone()

        if not result:
            logger.error("pgvector extension not found!")
            logger.error("   Please run as postgres user:")
            logger.error("   sudo -u postgres psql -d medical_codes_db -c 'CREATE EXTENSION vector;'")
            sys.stdout.flush()
            return False

        logger.info("pgvector extension is available")
        sys.stdout.flush()

        # Verify schema exists
        cursor.execute(f"""
            SELECT EXISTS (
                SELECT 1 FROM information_schema.schemata
                WHERE schema_name = '{schema}'
            )
        """)
        if not cursor.fetchone()[0]:
            logger.info(f"Schema '{schema}' does not exist, creating it...")
            cursor.execute(f"CREATE SCHEMA IF NOT EXISTS {schema}")
            connection.commit()

        table = CFG.TABLE_NAME
        dim = CFG.EMBEDDING_DIM

        logger.info(f"\nCreating table: {schema}.{table}")
        sys.stdout.flush()

        sql_commands = [
            # 1. Create main table
            # PK: (DX_CD, PJT_ID) — natural composite key, no surrogate
            (f"""
            CREATE TABLE IF NOT EXISTS {schema}.{table} (
                DX_CD                VARCHAR(20)       NOT NULL,
                PJT_ID               VARCHAR(20)       NOT NULL,
                OBS_NO               INTEGER           NOT NULL,
                DX_DSC               TEXT              NOT NULL,
                EMBEDDING_VECTOR_VAL vector({dim})     NOT NULL,
                SRCH_TXT             TSVECTOR                   ,
                CRE_TS               TIMESTAMP         NOT NULL DEFAULT CURRENT_TIMESTAMP,
                CONSTRAINT {table}_pkey    PRIMARY KEY (DX_CD, PJT_ID)
            )
            """, f"Create {table} table"),

            # 2. HNSW index for semantic vector search
            (f"""
            CREATE INDEX IF NOT EXISTS idx_hcc_embedding_hnsw
            ON {schema}.{table} USING hnsw (EMBEDDING_VECTOR_VAL vector_cosine_ops)
            WITH (m=16, ef_construction=200)
            """, "Create HNSW index for vector search"),

            # 3. GIN index for full-text keyword search
            (f"""
            CREATE INDEX IF NOT EXISTS idx_hcc_srch_txt
            ON {schema}.{table} USING gin(SRCH_TXT)
            """, "Create GIN index for full-text search"),

            # 4. Trigger function to auto-populate SRCH_TXT on INSERT/UPDATE
            (f"""
            CREATE OR REPLACE FUNCTION {schema}.update_hcc_srch_txt()
            RETURNS TRIGGER AS $$
            BEGIN
              NEW.SRCH_TXT := to_tsvector('english',
                COALESCE(NEW.DX_DSC, '') || ' ' ||
                COALESCE(NEW.DX_CD, ''));
              RETURN NEW;
            END;
            $$ LANGUAGE plpgsql
            """, "Create trigger function"),

            # 5. Attach trigger to table
            (f"""
            DROP TRIGGER IF EXISTS hcc_srch_txt_trigger ON {schema}.{table};
            CREATE TRIGGER hcc_srch_txt_trigger
            BEFORE INSERT OR UPDATE ON {schema}.{table}
            FOR EACH ROW EXECUTE FUNCTION {schema}.update_hcc_srch_txt()
            """, "Create trigger"),

            # 6. Grant permissions
            (f"""
            GRANT USAGE ON SCHEMA {schema} TO {user};
            GRANT ALL PRIVILEGES ON ALL TABLES IN SCHEMA {schema} TO {user};
            GRANT ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA {schema} TO {user}
            """, "Grant permissions"),
        ]

        logger.info("\nExecuting SQL commands...")
        sys.stdout.flush()

        for i, (sql, description) in enumerate(sql_commands, 1):
            try:
                logger.info(f"  [{i}/{len(sql_commands)}] {description}...")
                sys.stdout.flush()

                cursor.execute(sql)
                connection.commit()

                logger.info(f"      Success")
                sys.stdout.flush()

            except psycopg2.Error as e:
                logger.warning(f"      Warning: {str(e)[:150]}")
                sys.stdout.flush()
                connection.rollback()

        logger.info("\nAll SQL commands executed!")
        sys.stdout.flush()

        # Verify table
        logger.info("\nVerifying installation...")
        sys.stdout.flush()

        table_lower = table.lower()
        cursor.execute(f"""
            SELECT EXISTS (
                SELECT 1 FROM information_schema.tables
                WHERE table_schema = '{schema}'
                AND table_name = '{table_lower}'
            )
        """)

        if cursor.fetchone()[0]:
            logger.info(f"  Table '{schema}.{table}' exists")
            sys.stdout.flush()
        else:
            logger.error("  Table creation failed")
            sys.stdout.flush()
            return False

        # List indexes
        cursor.execute(f"""
            SELECT indexname FROM pg_indexes
            WHERE schemaname = '{schema}'
            AND tablename = '{table_lower}'
            ORDER BY indexname
        """)

        indexes = cursor.fetchall()
        logger.info(f"\n  Indexes created: {len(indexes)}")
        for idx, in indexes:
            logger.info(f"    - {idx}")
        sys.stdout.flush()

        # List columns
        cursor.execute(f"""
            SELECT column_name, data_type, is_nullable
            FROM information_schema.columns
            WHERE table_schema = '{schema}'
            AND table_name = '{table_lower}'
            ORDER BY ordinal_position
        """)

        columns = cursor.fetchall()
        logger.info(f"\n  Columns created: {len(columns)}")
        for col_name, col_type, nullable in columns:
            null_str = "NULL" if nullable == "YES" else "NOT NULL"
            logger.info(f"    - {col_name} ({col_type}) {null_str}")
        sys.stdout.flush()

        return True

    except psycopg2.OperationalError as e:
        logger.error(f"\nConnection Error: {e}")
        logger.error("\nPossible issues:")
        logger.error("  1. PostgreSQL is not running")
        logger.error("  2. Wrong host/port")
        logger.error("  3. Database doesn't exist")
        logger.error("  4. User doesn't have access")
        sys.stdout.flush()
        return False

    except psycopg2.Error as e:
        logger.error(f"\nPostgreSQL Error: {e}")
        sys.stdout.flush()
        import traceback
        traceback.print_exc()
        return False

    except Exception as e:
        logger.error(f"\nUnexpected Error: {e}")
        sys.stdout.flush()
        import traceback
        traceback.print_exc()
        return False

    finally:
        if cursor:
            cursor.close()
        if connection:
            connection.close()
            logger.info("\nDisconnected from PostgreSQL")
            sys.stdout.flush()


def main():
    """Main entry point"""

    sys.stdout = sys.stderr = open(sys.stdout.fileno(), 'w', buffering=1)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        stream=sys.stdout
    )
    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(
        description='Create PostgreSQL table for HCC diagnosis code embeddings'
    )

    parser.add_argument('--pg-host', default=CFG.PG_HOST,
                       help=f'PostgreSQL host (default: {CFG.PG_HOST})')
    parser.add_argument('--pg-port', type=int, default=CFG.PG_PORT,
                       help=f'PostgreSQL port (default: {CFG.PG_PORT})')
    parser.add_argument('--pg-user', default=CFG.PG_USER,
                       help=f'PostgreSQL user (default: {CFG.PG_USER})')
    parser.add_argument('--pg-password', default=CFG.PG_PASSWORD,
                       help='PostgreSQL password')
    parser.add_argument('--pg-database', default=CFG.PG_DATABASE,
                       help=f'PostgreSQL database (default: {CFG.PG_DATABASE})')
    parser.add_argument('--schema', default=CFG.PG_SCHEMA,
                       help=f'Schema namespace (default: {CFG.PG_SCHEMA})')
    parser.add_argument('--drop', action='store_true',
                       help='DROP the existing table and trigger before creating (use to recreate)')

    args = parser.parse_args()

    print("=" * 80)
    print(f"PostgreSQL {CFG.TABLE_NAME} Table Creation")
    print("=" * 80)
    print(f"Host: {args.pg_host}:{args.pg_port}")
    print(f"Database: {args.pg_database}")
    print(f"Schema: {args.schema}")
    print(f"Table: {args.schema}.{CFG.TABLE_NAME}")
    print(f"User: {args.pg_user}")
    print(f"Embedding model: {CFG.EMBEDDING_MODEL} ({CFG.EMBEDDING_DIM}-dim)")
    print(f"Drop first: {'YES' if args.drop else 'NO'}")
    print("=" * 80)
    sys.stdout.flush()

    conn_kwargs = dict(
        host=args.pg_host,
        port=args.pg_port,
        database=args.pg_database,
        user=args.pg_user,
        password=args.pg_password,
        schema=args.schema
    )

    if args.drop:
        print(f"\nDropping existing table {args.schema}.{CFG.TABLE_NAME}...")
        sys.stdout.flush()
        dropped = drop_hcc_table(**conn_kwargs)
        if not dropped:
            print("ERROR: Drop failed. Aborting.")
            sys.stdout.flush()
            return False
        print(f"Table dropped successfully.\n")
        sys.stdout.flush()

    success = create_hcc_table(**conn_kwargs)

    if success:
        print("\n" + "=" * 80)
        print("TABLE CREATION SUCCESSFUL")
        print("=" * 80)
        print(f"\nCreated:")
        print(f"  - Table: {args.schema}.{CFG.TABLE_NAME}")
        print(f"  - PK:  (DX_CD, PJT_ID) composite natural key")
        print(f"  - HNSW index for semantic vector search ({CFG.EMBEDDING_DIM}-dim)")
        print(f"  - GIN index for full-text keyword search (SRCH_TXT)")
        print(f"  - Trigger: hcc_srch_txt_trigger (auto-populates SRCH_TXT)")
        print(f"\nEmbedding model: {CFG.EMBEDDING_MODEL} ({CFG.EMBEDDING_DIM}-dim)")
        print(f"Supported PJT_ID values: HIX, MA")
        print("\nNext step: Run load_hcc_records.py --pjt-id HIX (or MA) to insert data")
    else:
        print("\n" + "=" * 80)
        print("TABLE CREATION FAILED")
        print("=" * 80)

    sys.stdout.flush()
    return success


if __name__ == "__main__":
    try:
        success = main()
        exit(0 if success else 1)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user")
        sys.stdout.flush()
        exit(1)
    except Exception as e:
        print(f"\n\nFatal error: {e}")
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        exit(1)
