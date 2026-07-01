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
    # Ordered so FK children are deleted before parents (table_chunk_store
    # references table_store).  Only tables that exist are deleted — guards
    # against migration 008 (table_chunk_store) not yet applied.
    _CLEAR_TABLES = (
        "table_chunk_store", "vector_store", "table_store",
        "clause_store", "document_store",
    )
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT table_name
                FROM information_schema.tables
                WHERE table_schema = 'manthan_rag_working'
                  AND table_name = ANY(%s)
                """,
                (list(_CLEAR_TABLES),),
            )
            existing = {row[0] for row in cur.fetchall()}
            for table in _CLEAR_TABLES:
                if table not in existing:
                    logger.warning(
                        "Skipping clear for %s — table not found "
                        "(migration may be pending).", table
                    )
                    continue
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
) -> dict[str, list[str]]:
    """Route content to stores by *content type*, not by document_type alone.

    Text routes by the document's nature (legal→clause_store, research→
    document_store, everything else→vector_store). Tables are a universal content
    stream: ANY document that contains tables stores them in table_store,
    regardless of its document_type — so a policy/legal/research PDF no longer
    silently drops its tables. Images are handled even earlier (stage 1b →
    image_store) and are not touched here.

    Returns a dict mapping store name → list of inserted Postgres UUID strings
    (only stores that were actually written to are included).
    """
    _clear_existing_chunks(document_id)

    stored_ids: dict[str, list[str]] = {}

    # ── TEXT — routed by document nature ──────────────────────────────
    if document_type == "legal" and legal_clauses and clause_embeddings is not None:
        ids = _store_clauses(document_id, legal_clauses, clause_embeddings, parsed_doc)
        if ids:
            stored_ids["clause_store"] = ids
    elif document_type == "research":
        ids = _store_research_chunks(document_id, chunks, embeddings)
        if ids:
            stored_ids["document_store"] = ids
    else:
        # policy / financial / entity / legal-without-extracted-clauses
        if chunks and len(embeddings) > 0:
            ids = _store_vector_chunks(document_id, chunks, embeddings)
            if ids:
                stored_ids["vector_store"] = ids

    # ── TABLES — universal content stream (any document type) ─────────
    if parsed_doc.tables:
        ids = _store_tables(document_id, parsed_doc, table_image_paths, table_embeddings)
        if ids:
            stored_ids["table_store"] = ids

    return stored_ids


def _store_vector_chunks(
    document_id: str,
    chunks: list[Chunk],
    embeddings: np.ndarray,
) -> list[str]:
    if not chunks:
        return []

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
        with conn.cursor() as cur:
            result = psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO manthan_rag_working.vector_store
                    (document_id, chunk_index, chunk_text, chunk_word_count, chunk_char_count,
                     page_number, page_numbers, bbox, section_title, section_level,
                     semantic_type, keywords, embedding, chunk_metadata)
                VALUES %s
                RETURNING id
                """,
                rows,
                template="""(
                    %s, %s, %s, %s, %s, %s, %s::int[], %s::jsonb, %s, %s, %s, %s::text[], %s::vector, %s::jsonb
                )""",
                page_size=500,
                fetch=True,
            )
    ids = [str(r[0]) for r in result]
    logger.info("Stored %d vector chunks for document %s", len(rows), document_id)
    return ids


def _store_tables(
    document_id: str,
    parsed_doc: ParsedDocument,
    image_paths: dict | None = None,
    table_embeddings: np.ndarray | None = None,
) -> list[str]:
    image_paths = image_paths or {}
    # Embeddings are positional, aligned with parsed_doc.tables order (same order
    # the orchestrator embeds them in). Missing/short → NULL embedding (defensive).
    # Embeddings are written for ALL document types (not financial-only).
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
        with conn.cursor() as cur:
            result = psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO manthan_rag_working.table_store
                    (document_id, table_index, table_title, page_number, bbox,
                     raw_text, markdown_text, json_data, csv_data,
                     row_count, col_count, has_numeric_data, has_currency, has_percentages,
                     image_storage_path, embedding)
                VALUES %s
                RETURNING id
                """,
                rows,
                template="(%s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
                page_size=200,
                fetch=True,
            )
    ids = [str(r[0]) for r in result]
    logger.info("Stored %d tables for document %s", len(rows), document_id)
    return ids


def _store_clauses(
    document_id: str,
    clauses: list[LegalClause],
    embeddings: np.ndarray,
    parsed_doc: ParsedDocument,
) -> list[str]:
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
        with conn.cursor() as cur:
            result = psycopg2.extras.execute_values(
                cur,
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
                RETURNING id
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
                fetch=True,
            )
    ids = [str(r[0]) for r in result]
    logger.info("Stored %d clauses for document %s", len(rows), document_id)
    return ids


def _store_research_chunks(
    document_id: str,
    chunks: list[Chunk],
    embeddings: np.ndarray,
) -> list[str]:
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
        with conn.cursor() as cur:
            result = psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO manthan_rag_working.document_store
                    (document_id, chunk_index, chunk_text, chunk_type,
                     page_number, section_title, embedding, chunk_metadata)
                VALUES %s
                RETURNING id
                """,
                rows,
                template="(%s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb)",
                page_size=500,
                fetch=True,
            )
    ids = [str(r[0]) for r in result]
    logger.info("Stored %d research chunks for document %s", len(rows), document_id)
    return ids


def _table_image_path(document_id: str, table_index: int) -> str:
    return f"tables/{document_id}/{table_index}.png"


def _image_rows(document_id: str, records: list[dict], embeddings) -> list[tuple]:
    rows = []
    for rec, emb in zip(records, embeddings):
        bbox_json = json.dumps(rec["bbox"]) if rec.get("bbox") else None
        rows.append((
            document_id,                                    # document_id
            rec["image_index"],                             # image_index
            rec.get("page_number"),                         # page_number
            bbox_json,                                      # bbox (::jsonb)
            rec["storage_path"],                            # storage_path
            rec["storage_bucket"],                          # storage_bucket
            rec.get("mime_type", "image/png"),              # mime_type
            rec.get("width"),                               # width
            rec.get("height"),                              # height
            rec.get("ocr_text"),                            # ocr_text (raw OCR, plain TEXT)
            rec.get("vlm_ocr_text"),                         # vlm_ocr_text (VLM transcription, plain TEXT)
            rec.get("structured_content"),                  # structured_content (plain TEXT)
            emb.tolist(),                                   # embedding (::vector)
            json.dumps(rec.get("image_metadata", {})),      # image_metadata (::jsonb)
            rec.get("content_type", "figure"),              # content_type
            rec.get("detected_store", "image_store"),       # detected_store (plain TEXT)
            "image_store",                                  # stored_in (updated later by routing)
        ))
    return rows


def delete_document_images(document_id: str) -> None:
    """Delete all image files from the storage bucket AND clear image_store rows.

    Called at the start of every ingest run so a reprocessed document starts
    with a clean slate. The original PDF is stored separately and is NOT touched.
    """
    from app.services.supabase_storage import delete_files

    # Fetch existing storage paths before clearing DB rows
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT storage_path, storage_bucket FROM manthan_rag_working.image_store WHERE document_id = %s",
                (document_id,),
            )
            rows = cur.fetchall()

    if rows:
        by_bucket: dict[str, list[str]] = {}
        for path, bucket in rows:
            if path and bucket:
                by_bucket.setdefault(bucket, []).append(path)
        for bucket, paths in by_bucket.items():
            try:
                delete_files(bucket, paths)
                logger.info("Deleted %d image file(s) from bucket for document %s", len(paths), document_id)
            except Exception as exc:
                logger.warning("Failed to delete image bucket files for document %s: %s", document_id, exc)

    # Clear DB rows (even if bucket deletion partially failed, avoid stale metadata)
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM manthan_rag_working.image_store WHERE document_id = %s",
                (document_id,),
            )


def _clear_existing_images(document_id: str) -> None:
    """Delete prior image_store rows for this document so re-ingest stays idempotent.

    Bucket files are already deleted by delete_document_images() at pipeline start;
    this is kept for within-run retry safety (no bucket files to remove at this point).
    """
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


def store_image_derived_chunks(document_id: str) -> None:
    """Cross-store step run after store_chunks().

    For every image_store row whose detected_store is 'table_store', 'vector_store',
    or 'clause_store', this function writes the extracted content into the appropriate
    content store and then updates image_store.stored_in so callers can discover where
    the data lives. Rows with detected_store='image_store' (figures) are left as-is.

    Must run AFTER store_chunks() so the regular-chunk clear does not wipe the
    rows this function inserts.
    """
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT id, image_index, page_number, bbox,
                          ocr_text, structured_content, embedding, detected_store
                   FROM manthan_rag_working.image_store
                   WHERE document_id = %s
                     AND detected_store IN ('table_store', 'vector_store', 'clause_store')
                   ORDER BY image_index""",
                (document_id,),
            )
            rows = cur.fetchall()

    if not rows:
        return

    for img_id, img_idx, page_num, bbox_raw, ocr_text, structured_content, embedding, detected_store in rows:
        # psycopg2 returns JSONB columns as Python dicts; serialise back for insert helpers
        bbox_json = json.dumps(bbox_raw) if isinstance(bbox_raw, dict) else bbox_raw
        content_text = (structured_content or ocr_text or "").strip()
        if not content_text:
            logger.debug(
                "image %s (doc %s) has detected_store=%s but no content — skipping cross-store",
                img_idx, document_id, detected_store,
            )
            continue

        emb_list = _normalise_vector(embedding)
        if emb_list is None:
            logger.debug("image %s (doc %s) has no embedding — skipping cross-store", img_idx, document_id)
            continue

        if detected_store == "table_store":
            _store_image_as_table(document_id, img_idx, page_num, bbox_json, structured_content, ocr_text, emb_list)
            _update_image_stored_in(img_id, "table_store")
            logger.debug("image %s stored in table_store", img_idx)
        elif detected_store == "vector_store":
            _store_image_as_text_chunk(document_id, img_idx, page_num, bbox_json, content_text, emb_list)
            _update_image_stored_in(img_id, "vector_store")
            logger.debug("image %s stored in vector_store", img_idx)
        elif detected_store == "clause_store":
            _store_image_as_clause(document_id, img_idx, page_num, bbox_json, content_text, emb_list)
            _update_image_stored_in(img_id, "clause_store")
            logger.debug("image %s stored in clause_store", img_idx)

    logger.info("store_image_derived_chunks: processed %d images for document %s", len(rows), document_id)


def store_table_crop_images(document_id: str, records: list[dict], embeddings) -> None:
    """Register table crop images in image_store AND ensure their OCR is in table_store.

    Each record dict must contain: table_index, page_number, bbox (dict|None),
    storage_path, storage_bucket, caption (str|None), ocr_text (str|None).

    Two writes happen per record:
    1. image_store  — always; content_type='table', stored_in='table_store'.
    2. table_store  — only when the row doesn't already exist (financial docs
                      have it from _store_tables(); every other doc type needs it
                      written here so stored_in='table_store' is accurate).
    """
    if not records:
        return

    # Idempotency: clear any prior table-crop rows for this document
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """DELETE FROM manthan_rag_working.image_store
                   WHERE document_id = %s AND image_index >= %s""",
                (document_id, _TABLE_CROP_IMAGE_STORE_OFFSET),
            )

    img_rows = []
    for rec, emb in zip(records, embeddings):
        bbox_json = json.dumps(rec["bbox"]) if isinstance(rec.get("bbox"), dict) else rec.get("bbox")
        emb_list = emb.tolist()

        # Table crops have no VLM extraction; use their OCR/caption text as structured_content
        # so the column is populated. Fall back through ocr_text -> caption -> "".
        ocr_text = rec.get("ocr_text")
        structured_content = rec.get("ocr_text") or rec.get("caption") or ""

        img_rows.append((
            document_id,                                                           # document_id
            _TABLE_CROP_IMAGE_STORE_OFFSET + rec["table_index"],                   # image_index
            rec.get("page_number"),                                                # page_number
            bbox_json,                                                             # bbox (::jsonb)
            rec["storage_path"],                                                   # storage_path
            rec["storage_bucket"],                                                 # storage_bucket
            "image/png",                                                           # mime_type
            None,                                                                  # width
            None,                                                                  # height
            ocr_text,                                                              # ocr_text
            ocr_text,                                                              # vlm_ocr_text (no VLM for crops; mirror OCR)
            structured_content,                                                    # structured_content
            emb_list,                                                              # embedding (::vector)
            json.dumps({"source": "table_crop", "table_index": rec["table_index"]}),  # image_metadata (::jsonb)
            "table",                                                               # content_type
            "table_store",                                                         # detected_store
            "table_store",                                                         # stored_in
        ))

        # Write OCR to table_store if not already there.
        # Financial docs have the row from _store_tables(); all other doc types need it here.
        _ensure_table_crop_ocr_in_table_store(document_id, rec, bbox_json, emb_list)

    from app.db.repositories.image_store import insert_images
    n = insert_images(img_rows)
    logger.info("Stored %d table crop images in image_store for document %s", n, document_id)


def _ensure_table_crop_ocr_in_table_store(
    document_id: str,
    rec: dict,
    bbox_json: str | None,
    embedding: list,
) -> None:
    """Insert table crop OCR into table_store only if that (document_id, table_index)
    row doesn't already exist — avoids duplicates for financial docs where
    _store_tables() already wrote the row."""
    raw = (rec.get("ocr_text") or "").strip()
    if not raw:
        return

    table_idx = rec["table_index"]
    title = rec.get("caption") or f"Table {table_idx}"
    has_currency = any(c in raw for c in ["$", "€", "£", "₹", "USD", "EUR", "INR"])
    has_pct = "%" in raw
    has_numeric = any(_is_numeric(tok) for tok in raw.split() if tok)

    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO manthan_rag_working.table_store
                    (document_id, table_index, table_title, page_number, bbox,
                     raw_text, markdown_text, json_data, csv_data,
                     row_count, col_count, has_numeric_data, has_currency,
                     has_percentages, embedding, table_metadata)
                SELECT %s, %s, %s, %s, %s::jsonb,
                       %s, %s, %s::jsonb, %s,
                       0, 0, %s, %s, %s, %s::vector, %s::jsonb
                WHERE NOT EXISTS (
                    SELECT 1 FROM manthan_rag_working.table_store
                    WHERE document_id = %s AND table_index = %s
                )
                """,
                (
                    document_id, table_idx, title, rec.get("page_number"), bbox_json,
                    raw, raw,
                    json.dumps({"headers": [], "rows": []}),
                    raw,
                    has_numeric, has_currency, has_pct,
                    embedding,
                    json.dumps({"source": "table_crop", "table_index": table_idx}),
                    # WHERE NOT EXISTS params
                    document_id, table_idx,
                ),
            )


# ── index offsets — keep image-derived rows from colliding with regular indices ──
# image_store.image_index: regular images use 0–N; table crop images use 20_000+
_TABLE_CROP_IMAGE_STORE_OFFSET = 20_000
# content-store indices for image-derived rows written by store_image_derived_chunks()
_IMAGE_TABLE_INDEX_OFFSET = 50_000
_IMAGE_CHUNK_INDEX_OFFSET = 50_000


def _store_image_as_table(
    document_id: str,
    img_idx: int,
    page_num: int | None,
    bbox_json: str | None,
    caption: str | None,
    ocr_text: str | None,
    embedding: list,
) -> None:
    """Insert an image-derived table row into table_store."""
    raw = ocr_text or ""
    title = caption or f"Image table (page {page_num})"
    json_data = json.dumps({"headers": [], "rows": []})
    csv_data = raw

    has_currency = any(c in raw for c in ["$", "€", "£", "₹", "USD", "EUR", "INR"])
    has_pct = "%" in raw
    has_numeric = any(_is_numeric(tok) for tok in raw.split() if tok)

    with get_db() as conn:
        psycopg2.extras.execute_values(
            conn.cursor(),
            """
            INSERT INTO manthan_rag_working.table_store
                (document_id, table_index, table_title, page_number, bbox,
                 raw_text, markdown_text, json_data, csv_data,
                 row_count, col_count, has_numeric_data, has_currency,
                 has_percentages, embedding, table_metadata)
            VALUES %s
            ON CONFLICT DO NOTHING
            """,
            [(
                document_id,
                _IMAGE_TABLE_INDEX_OFFSET + img_idx,
                title,
                page_num,
                bbox_json,
                raw,
                raw,
                json_data,
                csv_data,
                0,
                0,
                has_numeric,
                has_currency,
                has_pct,
                embedding,
                json.dumps({"source": "image", "image_index": img_idx}),
            )],
            template=(
                "(%s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb, %s,"
                " %s, %s, %s, %s, %s, %s::vector, %s::jsonb)"
            ),
        )


def _store_image_as_clause(
    document_id: str,
    img_idx: int,
    page_num: int | None,
    bbox_json: str | None,
    content_text: str,
    embedding: list,
) -> None:
    """Insert an image-derived clause row into clause_store."""
    with get_db() as conn:
        psycopg2.extras.execute_values(
            conn.cursor(),
            """
            INSERT INTO manthan_rag_working.clause_store
                (document_id, clause_index, clause_text, clause_word_count,
                 clause_type, page_number, page_numbers, section_path,
                 embedding, clause_metadata)
            VALUES %s
            ON CONFLICT DO NOTHING
            """,
            [(
                document_id,
                _IMAGE_CHUNK_INDEX_OFFSET + img_idx,
                content_text,
                len(content_text.split()),
                "general",
                page_num,
                [page_num] if page_num else [],
                [],
                embedding,
                json.dumps({"source": "image", "image_index": img_idx}),
            )],
            template=(
                "(%s, %s, %s, %s,"
                " %s, %s, %s::int[], %s::text[],"
                " %s::vector, %s::jsonb)"
            ),
        )


def _store_image_as_text_chunk(
    document_id: str,
    img_idx: int,
    page_num: int | None,
    bbox_json: str | None,
    text: str,
    embedding: list,
) -> None:
    """Insert an image-derived text chunk into vector_store."""
    with get_db() as conn:
        psycopg2.extras.execute_values(
            conn.cursor(),
            """
            INSERT INTO manthan_rag_working.vector_store
                (document_id, chunk_index, chunk_text, chunk_word_count, chunk_char_count,
                 page_number, page_numbers, bbox, section_title, section_level,
                 semantic_type, keywords, embedding, chunk_metadata)
            VALUES %s
            ON CONFLICT DO NOTHING
            """,
            [(
                document_id,
                _IMAGE_CHUNK_INDEX_OFFSET + img_idx,
                text,
                len(text.split()),
                len(text),
                page_num,
                [page_num] if page_num else [],
                bbox_json,
                None,
                None,
                "image_text",
                [],
                embedding,
                json.dumps({"source": "image", "image_index": img_idx}),
            )],
            template=(
                "(%s, %s, %s, %s, %s, %s, %s::int[], %s::jsonb, %s, %s,"
                " %s, %s::text[], %s::vector, %s::jsonb)"
            ),
        )


def _update_image_stored_in(image_id: str, stored_in: str) -> None:
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE manthan_rag_working.image_store SET stored_in = %s WHERE id = %s",
                (stored_in, image_id),
            )


def _normalise_vector(value) -> list | None:
    """Return a plain Python list from a pgvector embedding column value.
    psycopg2 with pgvector registered returns a list directly; without it,
    the value may arrive as a string like '[0.1,0.2,...]'."""
    if value is None:
        return None
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            import ast
            result = ast.literal_eval(value)
            if isinstance(result, list):
                return result
        except Exception:
            pass
    return None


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
