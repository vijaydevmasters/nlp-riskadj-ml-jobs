"""
CloudSQL Service-Account Connectivity Checker

Run this DIRECTLY ON THE GCP VM to verify that the VM's attached service
account can connect to Cloud SQL via the Cloud SQL Python Connector + IAM auth.

What this checks:
  1. GCP metadata server — confirms we're on a GCP VM, shows SA email and scopes
  2. Cloud SQL Connector + IAM — the exact connection method used by the pipeline
  3. Basic table access — COUNT(*) and a sample SELECT on riskadj.HCC_DX_EMBEDDING

Usage (run ON the VM):
    python check_cloudsql_auth.py

    # Override instance / database if needed:
    python check_cloudsql_auth.py \\
        --instance ihg-de-dev:us-central1:pgsql-de-dev \\
        --db-name  nlp_riskadj_ml \\
        --schema   riskadj
"""

import argparse
import json
import logging
import socket
import sys
import urllib.request
from typing import Optional

from config import SOLUTION_V2_CONFIG as CFG

# ─────────────────────────────────────────────────────────────────────────────
# Metadata helpers (stdlib only — no extra deps)
# ─────────────────────────────────────────────────────────────────────────────

_META = "http://metadata.google.internal/computeMetadata/v1"
_HDR  = {"Metadata-Flavor": "Google"}


def _meta(path: str, timeout: int = 5) -> Optional[str]:
    req = urllib.request.Request(f"{_META}/{path}", headers=_HDR)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode().strip()
    except Exception:
        return None


def _access_token(timeout: int = 8) -> Optional[str]:
    req = urllib.request.Request(
        f"{_META}/instance/service-accounts/default/token", headers=_HDR
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read()).get("access_token")
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Metadata check
# ─────────────────────────────────────────────────────────────────────────────

def check_metadata(logger: logging.Logger) -> dict:
    logger.info("─" * 60)
    logger.info("STEP 1 — GCP Metadata Server")
    logger.info("─" * 60)

    project = _meta("project/project-id")
    if not project:
        logger.error("  ✗ Metadata server unreachable — run this ON the GCP VM")
        return {"ok": False}

    logger.info(f"  ✓ Project:          {project}")

    vm   = _meta("instance/name")
    zone = _meta("instance/zone")
    if vm:
        logger.info(f"  ✓ VM name:          {vm}")
    if zone:
        logger.info(f"  ✓ Zone:             {zone.split('/')[-1]}")

    sa = _meta("instance/service-accounts/default/email")
    if sa:
        logger.info(f"  ✓ Service account:  {sa}")
    else:
        logger.warning("  ⚠ No default service account attached to this VM")

    scopes_raw = _meta("instance/service-accounts/default/scopes")
    has_scope = False
    if scopes_raw:
        scopes = scopes_raw.splitlines()
        has_scope = any(
            s.strip() in (
                "https://www.googleapis.com/auth/sqlservice.admin",
                "https://www.googleapis.com/auth/cloud-platform",
            )
            for s in scopes
        )
        short = [s.strip().split("/")[-1] for s in scopes]
        logger.info(f"  ✓ Scopes:           {', '.join(short)}")
        if has_scope:
            logger.info("  ✓ Cloud SQL / cloud-platform scope present")
        else:
            logger.warning("  ⚠ sqlservice.admin / cloud-platform scope NOT found")
            logger.warning("    → VM may need the 'Cloud SQL Client' IAM role")

    token = _access_token()
    if token:
        logger.info(f"  ✓ Access token fetched (len={len(token)})")
    else:
        logger.error("  ✗ Could not fetch access token")

    return {
        "ok": True,
        "project": project,
        "sa_email": sa,
        "has_scope": has_scope,
        "token": token,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 1.5 — Pre-flight: DB user registration + network reachability
# ─────────────────────────────────────────────────────────────────────────────

def check_preflight(
    instance: str,
    sa_email: Optional[str],
    token: Optional[str],
    logger: logging.Logger,
) -> None:
    """
    Two independent checks run before attempting the connector:
      A) Cloud SQL Admin API — lists registered IAM users on the instance.
         Distinguishes 'SA not a DB user' from a network/auth failure.
      B) TCP socket test to Cloud SQL Admin API endpoint (port 443).
         If this times out, the VM cannot reach GCP APIs at all.
    """
    logger.info("─" * 60)
    logger.info("STEP 1.5 — Pre-flight checks")
    logger.info("─" * 60)

    # Parse "project:region:instance_id" → project + instance_id
    parts = instance.split(":")
    if len(parts) != 3:
        logger.warning("  ⚠ Cannot parse instance name — skipping pre-flight checks")
        return
    project, region, instance_id = parts

    # ── A) TCP reachability to sqladmin.googleapis.com:443 ──────────────────
    sqladmin_host = "sqladmin.googleapis.com"
    try:
        sock = socket.create_connection((sqladmin_host, 443), timeout=6)
        sock.close()
        logger.info(f"  ✓ TCP reachable: {sqladmin_host}:443")
    except OSError as e:
        logger.error(f"  ✗ Cannot reach {sqladmin_host}:443 — {e}")
        logger.error("    → This VM has no route to GCP APIs. Check VPC / firewall egress rules.")
        logger.error("    → Private Google Access or Cloud NAT must be enabled on the subnet.")
        return  # No point calling the API if we can't reach it

    # ── B) Cloud SQL Admin API — list users on the instance ─────────────────
    if not token:
        logger.warning("  ⚠ No access token — skipping DB user registration check")
        return

    url = (
        f"https://sqladmin.googleapis.com/v1/projects/{project}"
        f"/instances/{instance_id}/users"
    )
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        logger.error(f"  ✗ Admin API returned HTTP {e.code}: {body[:200]}")
        logger.error("    → SA may lack 'Cloud SQL Client' or 'Cloud SQL Admin' role.")
        return
    except Exception as e:
        logger.error(f"  ✗ Admin API call failed: {e}")
        return

    users = data.get("items", [])
    iam_users = [u["name"] for u in users if u.get("type") == "CLOUD_IAM_SERVICE_ACCOUNT"]

    if not iam_users:
        logger.warning("  ⚠ No IAM service-account users registered on this instance at all")
    else:
        logger.info(f"  ✓ Registered IAM SA users: {', '.join(iam_users)}")

    # Check if this VM's SA is in the list
    # Cloud SQL strips ".gserviceaccount.com", so match both forms
    if sa_email:
        sa_short = sa_email.replace(".gserviceaccount.com", "")
        matched = any(
            u in (sa_email, sa_short) for u in iam_users
        )
        if matched:
            logger.info(f"  ✓ SA '{sa_email}' IS registered as a Cloud SQL IAM DB user")
            logger.info("    → The error is NOT caused by missing DB user registration")
            logger.info("    → Check VPC / private IP routing between VM region and Cloud SQL region")
            logger.info(f"      VM region inferred from zone, Cloud SQL region: {region}")
        else:
            logger.error(f"  ✗ SA '{sa_email}' is NOT registered as a Cloud SQL IAM DB user")
            logger.error("    → THIS IS THE LIKELY CAUSE OF THE CONNECTION ERROR")
            logger.error("    → Register it with (email WITHOUT .gserviceaccount.com):")
            logger.error(f"      gcloud sql users create {sa_short} \\")
            logger.error(f"        --instance={instance_id} --type=cloud_iam_service_account \\")
            logger.error(f"        --project={project}")
    else:
        logger.warning("  ⚠ No SA email available — cannot check DB user registration")


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Cloud SQL Connector + IAM auth
# ─────────────────────────────────────────────────────────────────────────────

def check_connector(
    instance: str,
    db_name: str,
    schema: str,
    table: str,
    logger: logging.Logger,
) -> bool:
    logger.info("─" * 60)
    logger.info("STEP 2 — Cloud SQL Python Connector (IAM auth)")
    logger.info("─" * 60)
    logger.info(f"  Instance: {instance}")
    logger.info(f"  Database: {db_name}")
    logger.info(f"  Table:    {schema}.{table}")

    # Check connector is installed
    try:
        from google.cloud.sql.connector import Connector
    except ImportError:
        logger.error("  ✗ cloud-sql-python-connector not installed")
        logger.error("    Install:  pip install 'cloud-sql-python-connector[psycopg2]'")
        return False

    # Resolve IAM user (inline — no dependency on cloudsql_connector.py)
    if CFG.PG_USER:
        db_user = CFG.PG_USER
    else:
        sa_email = _meta("instance/service-accounts/default/email")
        if not sa_email:
            logger.error("  ✗ PG_USER not set and metadata server did not return SA email")
            return False
        db_user = sa_email
    logger.info(f"  IAM user: {db_user}")

    # Connect via Private IP (instance has no public IP)
    try:
        from google.cloud.sql.connector import IPTypes
        connector = Connector()
        conn = connector.connect(
            instance,
            "pg8000",
            user=db_user,
            db=db_name,
            enable_iam_auth=True,
            ip_type=IPTypes.PRIVATE,
        )
        logger.info("  ✓ Connection established")
    except Exception as e:
        logger.error(f"  ✗ Connection failed: {e}")
        _hint(str(e), db_user, logger)
        return False

    # Query
    try:
        cur = conn.cursor()

        cur.execute("SELECT current_user, current_database();")
        row = cur.fetchone()
        logger.info(f"  ✓ current_user={row[0]}  current_database={row[1]}")

        cur.execute(f"SELECT COUNT(*) FROM {schema}.{table};")
        count = cur.fetchone()[0]
        logger.info(f"  ✓ Row count in {schema}.{table}: {count:,}")

        cur.execute(f"""
            SELECT DX_CD, PJT_ID, DX_DSC
            FROM {schema}.{table}
            LIMIT 3;
        """)
        rows = cur.fetchall()
        if rows:
            logger.info("  ✓ Sample rows:")
            for r in rows:
                logger.info(f"      DX_CD={r[0]}  PJT_ID={r[1]}  DX_DSC={str(r[2])[:60]}")
        else:
            logger.info("  ✓ Table is empty (no records loaded yet)")

        cur.close()
        conn.close()
        connector.close()
        logger.info("  ✓ PASSED")
        return True

    except Exception as e:
        logger.error(f"  ✗ Query failed: {e}")
        _hint(str(e), db_user, logger)
        return False


def _hint(err: str, user: str, logger: logging.Logger):
    e = err.lower()
    if "nonetype" in e and "decode" in e:
        # pg8000 handshake failure — SA not registered as a Cloud SQL DB user
        db_user_short = user.replace(".gserviceaccount.com", "")
        logger.error("    → The SA is not registered as a Cloud SQL IAM database user.")
        logger.error("      This is separate from the GCP IAM project role.")
        logger.error("      Register it with (use the email WITHOUT .gserviceaccount.com):")
        logger.error(f"      gcloud sql users create {db_user_short} \\")
        logger.error("        --instance=<INSTANCE> --type=cloud_iam_service_account")
        logger.error("    → Also verify private IP routing: the VM and Cloud SQL instance")
        logger.error("      must be in the same VPC (cross-region requires VPC peering).")
    elif "password authentication failed" in e or "no pg_hba.conf entry" in e:
        logger.error("    → IAM user may not exist on the instance. Add it with:")
        logger.error(f"      gcloud sql users create {user} \\")
        logger.error("        --instance=<INSTANCE> --type=cloud_iam_service_account")
    elif "permission denied" in e:
        logger.error(f"    → User '{user}' connected but lacks table access.")
        logger.error(f"      GRANT SELECT ON {CFG.PG_SCHEMA}.{CFG.TABLE_NAME} TO \"{user}\";")
    elif "does not exist" in e:
        logger.error("    → Database or table not found. Verify db name and schema.")
    elif "timeout" in e or "timed out" in e:
        logger.error("    → Connection timed out. Check VPC / private IP routing.")
    elif "ssl" in e:
        logger.error("    → SSL error. Connector handles SSL automatically; check library version.")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(
        description="Check GCP VM → Cloud SQL connectivity via IAM auth"
    )
    parser.add_argument("--instance", "-i",
                        default=CFG.PG_INSTANCE_CONNECTION_NAME,
                        help=f"Instance connection name (default: {CFG.PG_INSTANCE_CONNECTION_NAME})")
    parser.add_argument("--db-name",  default=CFG.PG_DATABASE,
                        help=f"Database (default: {CFG.PG_DATABASE})")
    parser.add_argument("--schema",   default=CFG.PG_SCHEMA,
                        help=f"Schema (default: {CFG.PG_SCHEMA})")
    parser.add_argument("--table",    default=CFG.TABLE_NAME,
                        help=f"Table (default: {CFG.TABLE_NAME})")
    args = parser.parse_args()

    print()
    print("=" * 65)
    print("  Cloud SQL Service-Account Connectivity Check")
    print("=" * 65)
    print(f"  Instance: {args.instance}")
    print(f"  Database: {args.db_name}")
    print(f"  Table:    {args.schema}.{args.table}")
    print(f"  Auth:     Cloud SQL Connector + IAM")
    print("=" * 65)
    print()

    # Step 1
    meta = check_metadata(logger)
    print()
    if not meta.get("ok"):
        sys.exit(1)

    # Step 1.5
    check_preflight(
        instance=args.instance,
        sa_email=meta.get("sa_email"),
        token=meta.get("token"),
        logger=logger,
    )
    print()

    # Step 2
    passed = check_connector(
        instance=args.instance,
        db_name=args.db_name,
        schema=args.schema,
        table=args.table,
        logger=logger,
    )

    print()
    print("=" * 65)
    if passed:
        print("  RESULT: ✓ PASSED — VM service account can reach Cloud SQL")
        print()
        print("  Next steps:")
        print("    python test_cloudsql_load.py          # insert/verify/delete 5 rows")
        print("    python load_hcc_records.py \\")
        print("        --csv data/hcc_data.csv --pjt-id HIX")
    else:
        print("  RESULT: ✗ FAILED — see diagnostic messages above")
        print()
        instance_short = args.instance.split(":")[-1]
        print("  Checklist:")
        print("    □ Service account has 'Cloud SQL Client' IAM role on the project")
        print("    □ SA is added as a Cloud SQL IAM user:")
        print("        gcloud sql users create <SA_EMAIL> \\")
        print(f"          --instance={instance_short} --type=cloud_iam_service_account")
        print("    □ cloud-sql-python-connector installed:")
        print("        pip install 'cloud-sql-python-connector[psycopg2]'")
        print("    □ Instance connection name is correct:")
        print(f"        {args.instance}")
    print("=" * 65)
    print()

    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
