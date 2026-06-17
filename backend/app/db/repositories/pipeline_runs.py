import logging
import uuid
from typing import Optional

from app.db.connection import get_db

logger = logging.getLogger(__name__)


def create_run(
    name: str,
    source: str = "local",
    description: Optional[str] = None,
    domain: Optional[str] = None,
    sub_domain: Optional[str] = None,
    category: Optional[str] = None,
    sub_category: Optional[str] = None,
) -> str:
    """Insert a pipeline_runs row and return its id."""
    run_id = str(uuid.uuid4())
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO manthan_rag_working.pipeline_runs
                    (id, name, description, source, domain, sub_domain, category, sub_category)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (run_id, name, description, source, domain, sub_domain, category, sub_category),
            )
    return run_id


def list_runs(limit: int = 20, offset: int = 0) -> tuple[list[dict], int]:
    """Return (rows, total) from pipeline_run_overview, newest first."""
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM manthan_rag_working.pipeline_run_overview")
            total = cur.fetchone()[0]

            cur.execute(
                """
                SELECT id, name, description, source, domain, sub_domain, category,
                       sub_category, started_at, created_at,
                       files_found, files_processed, files_failed, status
                FROM manthan_rag_working.pipeline_run_overview
                ORDER BY created_at DESC
                LIMIT %s OFFSET %s
                """,
                (limit, offset),
            )
            rows = cur.fetchall()

    items = [
        {
            "id": str(r[0]),
            "name": r[1],
            "description": r[2],
            "source": r[3],
            "domain": r[4],
            "sub_domain": r[5],
            "category": r[6],
            "sub_category": r[7],
            "started_at": r[8],
            "created_at": r[9],
            "files_found": r[10] or 0,
            "files_processed": r[11] or 0,
            "files_failed": r[12] or 0,
            "status": r[13],
        }
        for r in rows
    ]
    return items, total
