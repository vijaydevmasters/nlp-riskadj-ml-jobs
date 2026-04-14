"""
Cloud SQL Connection Helper

Provides a single, reusable psycopg2 connection factory backed by
google-cloud-sql-connector with IAM database authentication.

The service account email (db user) is:
  - taken from CFG.PG_USER if set, OR
  - auto-detected from the GCP instance metadata server when empty.

Usage (one-off connection):
    conn = create_connection()
    cur  = conn.cursor()
    ...
    conn.close()

Usage (process-level singleton for long-running services):
    # Call once at startup:
    init_connector()

    # Then in each request/node:
    conn = create_connection()
    ...
    conn.close()

    # Call once at shutdown:
    close_connector()
"""

import logging
import urllib.request
from typing import Optional

from config import SOLUTION_V2_CONFIG as CFG

logger = logging.getLogger(__name__)

# Process-level singleton so the Connector is not re-created per connection
_connector = None


def _fetch_sa_email_from_metadata(timeout: int = 5) -> str:
    """
    Retrieve the attached service-account email from the GCP metadata server.
    Raises RuntimeError if the metadata server is unreachable (not on a GCP VM).
    """
    url = (
        "http://metadata.google.internal/computeMetadata/v1"
        "/instance/service-accounts/default/email"
    )
    req = urllib.request.Request(url, headers={"Metadata-Flavor": "Google"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8").strip()
    except Exception as exc:
        raise RuntimeError(
            "Cannot reach GCP metadata server — is this running on a GCP VM? "
            f"Original error: {exc}"
        ) from exc


def get_db_user() -> str:
    """
    Return the Cloud SQL IAM database user.

    If CFG.PG_USER is set (non-empty), use it directly.
    Otherwise, auto-detect from the GCP metadata server.
    """
    if CFG.PG_USER:
        return CFG.PG_USER
    email = _fetch_sa_email_from_metadata()
    logger.debug(f"Auto-detected IAM db user from metadata: {email}")
    return email


def init_connector():
    """
    Initialise the process-level Cloud SQL Connector.
    Call once at application startup (e.g. FastAPI lifespan).
    Safe to call multiple times — re-uses existing instance.
    """
    global _connector
    if _connector is not None:
        return
    from google.cloud.sql.connector import Connector
    _connector = Connector()
    logger.info("Cloud SQL Connector initialised")


def close_connector():
    """
    Close the process-level connector.
    Call once at application shutdown.
    """
    global _connector
    if _connector is not None:
        try:
            _connector.close()
        except Exception:
            pass
        _connector = None
        logger.info("Cloud SQL Connector closed")


def create_connection():
    """
    Return a psycopg2 connection to Cloud SQL using IAM authentication.

    The connector is lazily initialised on the first call so this function
    works both in long-running services (where init_connector() was called at
    startup) and in standalone scripts (no explicit init needed).

    Caller is responsible for closing the connection.
    """
    global _connector

    try:
        from google.cloud.sql.connector import Connector, IPTypes
    except ImportError as exc:
        raise ImportError(
            "google-cloud-sql-connector is not installed.\n"
            "Install with:  pip install 'cloud-sql-python-connector[pg8000]'"
        ) from exc

    if _connector is None:
        _connector = Connector()
        logger.debug("Cloud SQL Connector lazily initialised")

    db_user = get_db_user()
    instance = CFG.PG_INSTANCE_CONNECTION_NAME

    logger.debug(
        f"Connecting to {instance} db={CFG.PG_DATABASE} user={db_user} (IAM, private IP)"
    )

    conn = _connector.connect(
        instance,
        "pg8000",
        user=db_user,
        db=CFG.PG_DATABASE,
        enable_iam_auth=True,
        ip_type=IPTypes.PRIVATE,
    )
    return conn
