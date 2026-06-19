import pytest
from app.db.connection import get_db

REQUIRED = {
    "id", "document_id", "image_index", "page_number", "bbox",
    "storage_path", "storage_bucket", "mime_type", "width", "height",
    "caption", "ocr_text", "embedding", "image_metadata", "created_at",
}


@pytest.mark.slow
def test_image_store_columns_exist():
    with get_db() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT column_name FROM information_schema.columns
               WHERE table_schema = 'manthan_rag_working' AND table_name = 'image_store'"""
        )
        cols = {r[0] for r in cur.fetchall()}
    assert REQUIRED <= cols, f"missing: {REQUIRED - cols}"


@pytest.mark.slow
def test_table_store_has_image_storage_path():
    with get_db() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT 1 FROM information_schema.columns
               WHERE table_schema = 'manthan_rag_working'
                 AND table_name = 'table_store' AND column_name = 'image_storage_path'"""
        )
        assert cur.fetchone() is not None
