"""image_store repository — bulk insert of extracted images with embeddings."""
import psycopg2.extras

from app.db.connection import get_db

_INSERT_SQL = """
    INSERT INTO manthan_rag_working.image_store
        (document_id, image_index, page_number, bbox, storage_path, storage_bucket,
         mime_type, width, height, caption, ocr_text, embedding, image_metadata,
         content_type, stored_in)
    VALUES %s
"""
_TEMPLATE = "(%s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb, %s, %s)"


def insert_images(rows: list[tuple]) -> int:
    if not rows:
        return 0
    with get_db() as conn:
        psycopg2.extras.execute_values(
            conn.cursor(), _INSERT_SQL, rows, template=_TEMPLATE, page_size=200,
        )
    return len(rows)
