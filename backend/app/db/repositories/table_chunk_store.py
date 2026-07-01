"""table_chunk_store repository — bulk insert of table row-window children.

Mirrors image_store.py style: one public function that takes pre-built row tuples
and bulk-inserts via psycopg2.extras.execute_values with page_size=200.

Column order matches the INSERT statement:
    document_id, table_id, table_index, chunk_index,
    row_start, row_end, serialized_text, page_number,
    embedding (::vector), chunk_metadata (::jsonb)
"""
import psycopg2.extras

from app.db.connection import get_db

_INSERT_SQL = """
    INSERT INTO manthan_rag_working.table_chunk_store
        (document_id, table_id, table_index, chunk_index,
         row_start, row_end, serialized_text, page_number,
         embedding, chunk_metadata)
    VALUES %s
"""

_TEMPLATE = (
    "(%s, %s, %s, %s,"
    " %s, %s, %s, %s,"
    " %s::vector, %s::jsonb)"
)


def insert_table_chunks(rows: list[tuple]) -> int:
    """Bulk-insert table row-window children into table_chunk_store.

    Parameters
    ----------
    rows : list of tuples, each with columns in the order defined by _INSERT_SQL /
           _TEMPLATE above:
           (document_id, table_id, table_index, chunk_index,
            row_start, row_end, serialized_text, page_number,
            embedding_list_or_None, chunk_metadata_json_str)

    Returns the number of rows inserted.
    """
    if not rows:
        return 0
    with get_db() as conn:
        psycopg2.extras.execute_values(
            conn.cursor(),
            _INSERT_SQL,
            rows,
            template=_TEMPLATE,
            page_size=200,
        )
    return len(rows)
