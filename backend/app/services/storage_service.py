"""
Storage service — routes content to Supabase stores by *content type*.

Text routes by document nature:
  policy / entity / financial → vector_store
  legal                       → clause_store  (with Gemma-enriched metadata)
  research                    → document_store

Content streams routed independent of document_type:
  tables → table_store   (ANY document with tables — embedded + searchable)
  images → image_store   (written earlier in stage 1b; not handled here)
"""
import csv
import io
import json
import logging

import numpy as np
import psycopg2.extras

from app.db.connection import get_db
from app.models.document import Chunk, LegalClause, ParsedDocument, TableChunk

logger = logging.getLogger(__name__)


def _clear_existing_chunks(document_id: str) -> None:
    """Delete all stored text/table data for this document before re-inserting on
    reprocess. image_store is intentionally excluded: images are written in a
    separate, earlier pipeline stage (1b) and own their own idempotency via
    store_images(); clearing image_store here would wipe the images that stage
    already inserted for this same document during this run."""
    with get_db() as conn:
        with conn.cursor() as cur:
            for table in ("vector_store", "table_store", "clause_store", "document_store"):
                cur.execute(
                    f"DELETE FROM manthan_rag_working.{table} WHERE document_id = %s",
                    (document_id,),
                )


def store_chunks(
    document_id: str,
    document_type: str,
    chunks: list[Chunk],
    embeddings: np.ndarray,
    parsed_doc: ParsedDocument,
    legal_clauses: list[LegalClause] | None = None,
    clause_embeddings: np.ndarray | None = None,
    table_image_paths: dict | None = None,
    table_embeddings: np.ndarray | None = None,
) -> None:
    """Route content to stores by *content type*, not by document_type alone.

    Text routes by the document's nature (legal→clause_store, research→
    document_store, everything else→vector_store). Tables are a universal content
    stream: ANY document that contains tables stores them in table_store,
    regardless of its document_type — so a policy/legal/research PDF no longer
    silently drops its tables. Images are handled even earlier (stage 1b →
    image_store) and are not touched here.
    """
    _clear_existing_chunks(document_id)

    # ── TEXT — routed by document nature ──────────────────────────────
    if document_type == "legal" and legal_clauses and clause_embeddings is not None:
        _store_clauses(document_id, legal_clauses, clause_embeddings, parsed_doc)
    elif document_type == "research":
        _store_research_chunks(document_id, chunks, embeddings)
    else:
        # policy / financial / entity / legal-without-extracted-clauses
        if chunks and len(embeddings) > 0:
            _store_vector_chunks(document_id, chunks, embeddings)

    # ── TABLES — universal content stream (any document type) ─────────
    if parsed_doc.tables:
        _store_tables(document_id, parsed_doc, table_image_paths, table_embeddings)


def _store_vector_chunks(
    document_id: str,
    chunks: list[Chunk],
    embeddings: np.ndarray,
) -> None:
    if not chunks:
        return

    rows = []
    for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
        bbox_json = None
        if chunk.bbox:
            bbox_json = json.dumps({
                "x1": chunk.bbox.x1, "y1": chunk.bbox.y1,
                "x2": chunk.bbox.x2, "y2": chunk.bbox.y2,
            })
        rows.append((
            document_id,
            chunk.chunk_index,
            chunk.chunk_text,
            len(chunk.chunk_text.split()),
            len(chunk.chunk_text),
            chunk.page_number,
            chunk.page_numbers,
            bbox_json,
            chunk.section_title,
            chunk.section_level,
            chunk.semantic_type,
            chunk.keywords,
            emb.tolist(),
            json.dumps(chunk.chunk_metadata),
        ))

    with get_db() as conn:
        psycopg2.extras.execute_values(
            conn.cursor(),
            """
            INSERT INTO manthan_rag_working.vector_store
                (document_id, chunk_index, chunk_text, chunk_word_count, chunk_char_count,
                 page_number, page_numbers, bbox, section_title, section_level,
                 semantic_type, keywords, embedding, chunk_metadata)
            VALUES %s
            """,
            rows,
            template="""(
                %s, %s, %s, %s, %s, %s, %s::int[], %s::jsonb, %s, %s, %s, %s::text[], %s::vector, %s::jsonb
            )""",
            page_size=500,
        )
    logger.info("Stored %d vector chunks for document %s", len(rows), document_id)


def _store_tables(
    document_id: str,
    parsed_doc: ParsedDocument,
    image_paths: dict | None = None,
    table_embeddings: np.ndarray | None = None,
) -> None:
    image_paths = image_paths or {}
    # Embeddings are positional, aligned with parsed_doc.tables order (same order
    # the orchestrator embeds them in). Missing/short → NULL embedding (defensive).
    have_embeddings = table_embeddings is not None and len(table_embeddings) >= len(parsed_doc.tables)
    rows = []
    for i, table in enumerate(parsed_doc.tables):
        json_data = json.dumps({"headers": table.headers, "rows": table.rows})
        csv_data = _to_csv(table.headers, table.rows)
        bbox_json = None
        if table.bbox:
            bbox_json = json.dumps({
                "x1": table.bbox.x1, "y1": table.bbox.y1,
                "x2": table.bbox.x2, "y2": table.bbox.y2,
            })

        has_currency = any(
            any(c in cell for c in ["$", "€", "£", "₹", "USD", "EUR", "INR"])
            for row in table.rows for cell in row
        )
        has_percentages = any("%" in cell for row in table.rows for cell in row)
        has_numeric = any(
            _is_numeric(cell) for row in table.rows for cell in row
        )

        embedding = table_embeddings[i].tolist() if have_embeddings else None

        rows.append((
            document_id,
            table.table_index,
            table.caption,
            table.page_number,
            bbox_json,
            table.raw_text,
            table.markdown_text,
            json_data,
            csv_data,
            len(table.rows),
            len(table.headers),
            has_numeric,
            has_currency,
            has_percentages,
            image_paths.get(table.table_index),
            embedding,
        ))

    with get_db() as conn:
        psycopg2.extras.execute_values(
            conn.cursor(),
            """
            INSERT INTO manthan_rag_working.table_store
                (document_id, table_index, table_title, page_number, bbox,
                 raw_text, markdown_text, json_data, csv_data,
                 row_count, col_count, has_numeric_data, has_currency, has_percentages,
                 image_storage_path, embedding)
            VALUES %s
            """,
            rows,
            template="(%s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
            page_size=200,
        )
    logger.info("Stored %d tables for document %s", len(rows), document_id)


def _store_clauses(
    document_id: str,
    clauses: list[LegalClause],
    embeddings: np.ndarray,
    parsed_doc: ParsedDocument,
) -> None:
    rows = []
    for clause, emb in zip(clauses, embeddings):
        rows.append((
            document_id,
            clause.clause_index,
            clause.clause_number,
            clause.clause_title,
            clause.clause_text,
            len(clause.clause_text.split()),
            clause.clause_type,
            clause.risk_level,
            clause.risk_rationale,
            clause.obligor,
            clause.obligee,
            clause.parties_mentioned or [],
            json.dumps(clause.key_dates) if clause.key_dates else None,
            json.dumps(clause.monetary_values) if clause.monetary_values else None,
            clause.page_number,
            clause.page_numbers,
            clause.section_path,
            emb.tolist(),
            json.dumps(clause.clause_metadata),
        ))

    with get_db() as conn:
        psycopg2.extras.execute_values(
            conn.cursor(),
            """
            INSERT INTO manthan_rag_working.clause_store
                (document_id, clause_index, clause_number, clause_title,
                 clause_text, clause_word_count, clause_type,
                 risk_level, risk_rationale,
                 obligor, obligee, parties_mentioned,
                 key_dates, monetary_values,
                 page_number, page_numbers, section_path,
                 embedding, clause_metadata)
            VALUES %s
            """,
            rows,
            template=(
                "(%s, %s, %s, %s, %s, %s, %s,"
                " %s, %s,"
                " %s, %s, %s::text[],"
                " %s::jsonb, %s::jsonb,"
                " %s, %s::int[], %s::text[],"
                " %s::vector, %s::jsonb)"
            ),
            page_size=200,
        )
    logger.info("Stored %d clauses for document %s", len(rows), document_id)


def _store_research_chunks(
    document_id: str,
    chunks: list[Chunk],
    embeddings: np.ndarray,
) -> None:
    rows = []
    for chunk, emb in zip(chunks, embeddings):
        rows.append((
            document_id,
            chunk.chunk_index,
            chunk.chunk_text,
            "body",
            chunk.page_number,
            chunk.section_title,
            emb.tolist(),
            json.dumps(chunk.chunk_metadata),
        ))

    with get_db() as conn:
        psycopg2.extras.execute_values(
            conn.cursor(),
            """
            INSERT INTO manthan_rag_working.document_store
                (document_id, chunk_index, chunk_text, chunk_type,
                 page_number, section_title, embedding, chunk_metadata)
            VALUES %s
            """,
            rows,
            template="(%s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb)",
            page_size=500,
        )
    logger.info("Stored %d research chunks for document %s", len(rows), document_id)


def _table_image_path(document_id: str, table_index: int) -> str:
    return f"tables/{document_id}/{table_index}.png"


def _image_rows(document_id: str, records: list[dict], embeddings) -> list[tuple]:
    rows = []
    for rec, emb in zip(records, embeddings):
        bbox_json = json.dumps(rec["bbox"]) if rec.get("bbox") else None
        rows.append((
            document_id,
            rec["image_index"],
            rec.get("page_number"),
            bbox_json,
            rec["storage_path"],
            rec["storage_bucket"],
            rec.get("mime_type", "image/png"),
            rec.get("width"),
            rec.get("height"),
            rec.get("caption"),
            rec.get("ocr_text"),
            emb.tolist(),
            json.dumps(rec.get("image_metadata", {})),
        ))
    return rows


def _clear_existing_images(document_id: str) -> None:
    """Delete prior image_store rows for this document so re-ingest stays idempotent."""
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM manthan_rag_working.image_store WHERE document_id = %s",
                (document_id,),
            )


def store_images(document_id: str, records: list[dict], embeddings) -> None:
    if not records:
        return
    from app.db.repositories.image_store import insert_images
    _clear_existing_images(document_id)
    n = insert_images(_image_rows(document_id, records, embeddings))
    logger.info("Stored %d images for document %s", n, document_id)


def _to_csv(headers: list[str], rows: list[list[str]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    if headers:
        writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue()


def _is_numeric(s: str) -> bool:
    cleaned = s.replace(",", "").replace("$", "").replace("€", "").replace("%", "").strip()
    try:
        float(cleaned)
        return True
    except ValueError:
        return False
