import logging
from contextlib import contextmanager
from typing import Generator

import psycopg2
import psycopg2.pool
from pgvector.psycopg2 import register_vector

from app.config import settings

logger = logging.getLogger(__name__)

_pool: psycopg2.pool.ThreadedConnectionPool | None = None


def get_pool() -> psycopg2.pool.ThreadedConnectionPool:
    global _pool
    if _pool is None:
        _pool = psycopg2.pool.ThreadedConnectionPool(
            minconn=2,
            maxconn=10,
            host=settings.SUPABASE_HOST,
            port=settings.SUPABASE_PORT,
            dbname=settings.SUPABASE_DB,
            user=settings.SUPABASE_USER,
            password=settings.SUPABASE_PASSWORD,
            sslmode=settings.DB_SSLMODE,
            options=f"-c search_path={settings.SUPABASE_SCHEMA},public,extensions",
        )
        logger.info("Database connection pool created")
    return _pool


@contextmanager
def get_db() -> Generator[psycopg2.extensions.connection, None, None]:
    pool = get_pool()
    conn = pool.getconn()
    try:
        register_vector(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        pool.putconn(conn)


def check_db_health() -> bool:
    try:
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        return True
    except Exception as exc:
        logger.error("DB health check failed: %s", exc)
        return False
