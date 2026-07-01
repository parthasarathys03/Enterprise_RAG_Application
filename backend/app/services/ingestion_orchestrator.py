"""
Celery ingestion pipeline task.

Stages (in order):
  1. parsing   — Docling PDF → ParsedDocument
  2. routing   — Gemma 4 / rule-based → document_type
  3. chunking  — type-aware chunker → Chunk list
  4. embedding — BGE bge-large-en-v1.5 → numpy vectors
  5. storing   — bulk insert into correct Supabase store

Each stage writes progress updates to ingestion_jobs so the frontend
can poll GET /api/v1/ingest/status/{job_id} for live updates.
"""
import json
import logging
import tempfile
import time
import traceback
from pathlib import Path

from app.core.background_tasks import celery_app
from app.db.repositories import document_registry as doc_repo
from app.db.repositories import ingestion_jobs as job_repo
from app.services.supabase_storage import upload_file

logger = logging.getLogger(__name__)

# Pre-load BGE model at worker startup (avoids 1.3GB reload on each task)
try:
    from app.services.embedding_service import warmup
    warmup()
except Exception as _warmup_err:
    logger.warning("Embedding model warmup failed: %s", _warmup_err)


@celery_app.task(bind=True, max_retries=2, default_retry_delay=30)
def ingest_document(self, document_id: str, storage_path: str, job_id: str) -> dict:
    """
    Full ingestion pipeline for a single document.

    Feature 1.6 back-compat wrapper
    --------------------------------
    When INGESTION_STAGED_ENABLED=True, this task delegates immediately to the
    two-task chain via ingestion_tasks.dispatch_ingestion().  The chain's first
    task (parse_document_task) will execute in the "parse" queue; the second
    (chunk_embed_store_task) in the "embed" queue.  This task itself returns
    quickly; status tracking is done inside the chain tasks.

    When INGESTION_STAGED_ENABLED=False (default), the full monolithic body
    below runs unchanged — behaviour is byte-identical to before Feature 1.6.

    Downloads from Supabase Storage, processes, then removes the local temp copy.
    Returns a summary dict with chunk counts per store.
    """
    from app.config import settings as _cfg
    if _cfg.INGESTION_STAGED_ENABLED:
        # Delegate to the two-task chain.  dispatch_ingestion() uses apply_async
        # with task_id=job_id so the job_id convention is preserved.
        from app.services.ingestion_tasks import dispatch_ingestion
        dispatch_ingestion(document_id, storage_path, job_id)
        return {"delegated": True, "document_id": document_id, "job_id": job_id}
    # ── Flag OFF: run the original monolithic pipeline ────────────────────────
    stage_times: dict[str, float] = {}
    temp_file: Path | None = None

    try:
        # ── Clean up previous run's image data ───────────────
        # Delete old bucket files (images/ and tables/ paths) and image_store rows
        # so reprocessing always starts from a clean slate. No-op on first ingestion.
        from app.services.storage_service import delete_document_images
        try:
            delete_document_images(document_id)
        except Exception as _cleanup_exc:
            logger.warning("[%s] Pre-ingest image cleanup failed (non-fatal): %s", document_id, _cleanup_exc)

        # ── Download from Supabase Storage ───────────────────
        from app.config import settings
        from app.services.supabase_storage import download_file
        file_bytes = download_file(settings.SUPABASE_STORAGE_BUCKET, storage_path)

        # Docling routes by file extension — the temp file MUST carry the real
        # extension so a .docx is not silently processed as a PDF.
        import os as _os
        _real_ext = _os.path.splitext(storage_path)[1].lower() or ".pdf"
        tmp = tempfile.NamedTemporaryFile(suffix=_real_ext, delete=False)
        tmp.write(file_bytes)
        tmp.close()
        temp_file = Path(tmp.name)
        local_path = str(temp_file)

        # ── Stage 1: PARSING ─────────────────────────────────
        job_repo.update_job(job_id, "parsing", progress=0)
        doc_repo.update_status(document_id, "parsing")
        t0 = time.monotonic()

        # Fast pre-scan (PyMuPDF, ~instant) → total page count + per-page image
        # estimate written BEFORE Docling, so the UI shows all pages (and the
        # upcoming workload) the moment parsing starts.
        _prescan = None
        try:
            _prescan = _prescan_pages(local_path)
            job_repo.update_job(
                job_id, "parsing", progress=5,
                stage_detail={"parsing": {"pages": _prescan, "total_pages": len(_prescan),
                                          "pages_done": 0, "phase": "parsing"}},
            )
        except Exception as _ps_exc:
            # warning (not debug): a failed pre-scan means NO live per-page UI
            # during parsing — usually a missing PyMuPDF (fitz) install. Surface
            # it so a silent dependency gap doesn't masquerade as "parse is slow".
            logger.warning("[%s] page pre-scan skipped (live parsing UI will be blank): %s",
                           document_id, _ps_exc)

        # Live per-page progress: the chunked parser calls this after every page
        # chunk so the frontend can show "X of N pages done" with real counts.
        def _on_parse_progress(pages_done: int, total_pages: int, pages: list) -> None:
            pct = 5 + int((pages_done / total_pages) * 90) if total_pages else 50
            job_repo.update_job(
                job_id, "parsing", progress=min(95, pct),
                stage_detail={"parsing": {"pages": pages, "total_pages": total_pages,
                                          "pages_done": pages_done, "phase": "parsing"}},
            )

        from app.services.document_parser import parse_document
        parsed_doc = parse_document(
            local_path, document_id, on_progress=_on_parse_progress, prescan=_prescan,
        )

        stage_times["parsing"] = time.monotonic() - t0
        # Final accurate per-page breakdown (every page marked done).
        try:
            _breakdown = _build_page_breakdown(parsed_doc)
            for _p in _breakdown:
                _p["done"] = True
        except Exception as _pb_exc:
            logger.debug("[%s] page breakdown skipped: %s", document_id, _pb_exc)
            _breakdown = None
        job_repo.update_job(
            job_id, "parsing", progress=100,
            stage_timing=("parsing", stage_times["parsing"]),
            **({"stage_detail": {"parsing": {"pages": _breakdown,
                                             "total_pages": parsed_doc.page_count,
                                             "pages_done": parsed_doc.page_count,
                                             "phase": "done"}}} if _breakdown is not None else {}),
        )
        doc_repo.update_status(
            document_id, "parsed",
            parsed_at=True,
            page_count=parsed_doc.page_count,
            word_count=parsed_doc.word_count,
            has_tables=parsed_doc.has_tables,
            has_images=parsed_doc.has_images,
            doc_title=parsed_doc.metadata.get("title"),
            doc_author=parsed_doc.metadata.get("author"),
        )
        logger.info("[%s] Parsed: %d pages, %d blocks, %d tables",
                    document_id, parsed_doc.page_count,
                    len(parsed_doc.text_blocks), len(parsed_doc.tables))

        # ── Stage 1b: IMAGES (extract → OCR + VLM extraction → upload → embed → store) ──
        # Stored INCREMENTALLY — one image at a time — so the UI's Image Analysis
        # panel renders each figure the moment it's done instead of waiting the
        # full ~Ns for the whole batch. progress climbs 0→100 across the N images.
        if parsed_doc.images:
            job_repo.update_job(job_id, "images", progress=0)
            t0 = time.monotonic()
            try:
                from app.config import settings as _settings
                from app.services.storage_service import clear_document_images, append_images
                from app.services.image_prefilter import ImagePrefilter

                bucket = _settings.SUPABASE_STORAGE_BUCKET
                n_images = len(parsed_doc.images)
                clear_document_images(document_id)   # once — appends below survive
                prefilter = ImagePrefilter()         # one per doc (duplicate detection state)
                stored = 0
                for i, img in enumerate(parsed_doc.images):
                    res = _build_one_image_record(img, document_id, bucket, prefilter)
                    if res is not None:
                        rec, _embed_text = res
                        # image_store is a pure repository — no embedding here.
                        # The destination-store embedding is generated later in
                        # store_image_derived_chunks from the destination content.
                        append_images(document_id, [rec])       # no clear — append
                        stored += 1
                    # bump progress after every image so the UI count climbs live
                    job_repo.update_job(
                        job_id, "images", progress=round((i + 1) / n_images * 100),
                    )
                if stored:
                    logger.info("[%s] Stored %d/%d images (incremental)", document_id, stored, n_images)
                else:
                    logger.warning(
                        "[%s] %d image(s) detected but 0 records built — all uploads/captions failed",
                        document_id, len(parsed_doc.images),
                    )
            except Exception as img_exc:
                logger.error("[%s] Image stage failed (non-fatal):\n%s",
                             document_id, traceback.format_exc())
            job_repo.update_job(
                job_id, "images", progress=100,
                stage_timing=("images", time.monotonic() - t0),
            )

        # ── Stage 2: ROUTING ──────────────────────────────────
        job_repo.update_job(job_id, "routing", progress=0)
        t0 = time.monotonic()

        from app.services.router_service import classify_document
        router_result = classify_document(parsed_doc)

        stage_times["routing"] = time.monotonic() - t0
        job_repo.update_job(
            job_id, "routing", progress=100,
            stage_timing=("routing", stage_times["routing"]),
        )
        doc_repo.update_status(
            document_id, "routed",
            document_type=router_result.document_type,
            document_subtype=router_result.document_subtype,
            router_confidence=router_result.confidence,
            router_reasoning=router_result.reasoning,
            doc_summary=router_result.doc_summary,
            doc_title=router_result.doc_title or parsed_doc.metadata.get("title"),
            doc_author=router_result.doc_author,
        )
        logger.info("[%s] Routed as '%s' (confidence=%.2f, fallback=%s)",
                    document_id, router_result.document_type,
                    router_result.confidence, router_result.used_fallback)

        # ── Stage 3: CHUNKING ─────────────────────────────────
        job_repo.update_job(job_id, "chunking", progress=0)
        t0 = time.monotonic()

        from app.services.chunker import chunk_document
        chunks = chunk_document(parsed_doc, router_result.document_type)
        legal_clauses = None
        if router_result.document_type == "legal":
            # Gemma-first: extracts clause boundaries AND all metadata in one pass.
            # Falls back to regex internally when Gemma is unavailable or too many
            # segments fail. Regex fallback produces structural-only clauses →
            # we run enrich_clauses_batch() after to fill the metadata columns.
            from app.services.gemma_clause_extractor import extract_clauses_gemma
            job_repo.update_job(job_id, "chunking", progress=30)
            legal_clauses, _extraction_meta = extract_clauses_gemma(parsed_doc)
            logger.info(
                "[%s] Clause extraction: %d clauses, source=%s%s",
                document_id, len(legal_clauses), _extraction_meta.source,
                f" (fallback: {_extraction_meta.fallback_reason})"
                if _extraction_meta.fallback_reason else "",
            )
            if _extraction_meta.source == "regex" and legal_clauses:
                # Regex gave us boundaries only — enrich metadata separately.
                try:
                    from app.services.clause_enrichment_service import enrich_clauses_batch
                    job_repo.update_job(job_id, "chunking", progress=70)
                    legal_clauses = enrich_clauses_batch(legal_clauses)
                    logger.info("[%s] Enriched %d regex clauses", document_id, len(legal_clauses))
                except Exception as _enr_exc:
                    logger.warning("[%s] Clause enrichment failed (non-fatal): %s", document_id, _enr_exc)

        stage_times["chunking"] = time.monotonic() - t0
        total_units = len(legal_clauses or chunks)
        job_repo.update_job(
            job_id, "chunking", progress=100,
            total_chunks=total_units,
            stage_timing=("chunking", stage_times["chunking"]),
        )
        doc_repo.update_status(document_id, "chunked", chunked_at=True)
        logger.info("[%s] Chunked: %d units (type=%s)",
                    document_id, total_units, router_result.document_type)

        # ── Stage 4: EMBEDDING ────────────────────────────────
        job_repo.update_job(job_id, "embedding", progress=0)
        t0 = time.monotonic()

        from app.services.embedding_service import embed_passages
        import numpy as np

        if router_result.document_type == "legal" and legal_clauses:
            texts_to_embed = [c.clause_text for c in legal_clauses]
        else:
            texts_to_embed = [c.chunk_text for c in chunks]

        embeddings = embed_passages(texts_to_embed) if texts_to_embed else np.empty((0, 1024), dtype="float32")

        # Embed table summaries for ANY document with tables — tables are a
        # universal content stream (table_store), not financial-only.
        # Feature 1.5: use build_table_summary_text() for richer parent summary text
        # and also build child row-windows + embed them in one batched call.
        table_embeddings = np.empty((0, 1024), dtype="float32")
        table_child_chunks: list = []       # list[TableRowChunk]
        table_child_embeddings = np.empty((0, 1024), dtype="float32")
        if parsed_doc.tables:
            from app.services.table_chunker import chunk_tables
            from app.config import settings as _cfg
            # Build parent summary texts AND all child row-windows in one call
            table_child_chunks, parent_summary_texts = chunk_tables(
                parsed_doc.tables,
                max_tokens=_cfg.TABLE_CHUNK_MAX_TOKENS,
                max_rows=_cfg.TABLE_CHUNK_MAX_ROWS,
                overlap_rows=_cfg.TABLE_CHUNK_OVERLAP_ROWS,
                max_windows_per_table=_cfg.TABLE_MAX_WINDOWS_PER_TABLE,
            )
            # Parent summary embeddings (one per table, aligned to tables order)
            table_embeddings = embed_passages(parent_summary_texts)
            # Child window embeddings (one per TableRowChunk)
            if table_child_chunks:
                child_texts = [c.serialized_text for c in table_child_chunks]
                table_child_embeddings = embed_passages(child_texts)
                logger.info(
                    "[%s] Table children: %d windows across %d tables",
                    document_id, len(table_child_chunks), len(parsed_doc.tables),
                )

        stage_times["embedding"] = time.monotonic() - t0
        job_repo.update_job(
            job_id, "embedding", progress=100,
            stage_timing=("embedding", stage_times["embedding"]),
        )
        doc_repo.update_status(document_id, "embedded", embedded_at=True)
        logger.info("[%s] Embedded: %d vectors (dim=1024)", document_id, len(embeddings))

        # ── Stage 5: STORING ──────────────────────────────────
        job_repo.update_job(job_id, "storing", progress=0)
        t0 = time.monotonic()

        from app.config import settings as _settings
        from app.services.storage_service import (
            store_chunks, store_image_derived_chunks,
            store_table_crop_images, _table_image_path,
        )

        # Upload cropped table images to the bucket (best-effort), collect paths
        # and build records for image_store registration.
        table_image_paths: dict = {}
        table_image_records: list[dict] = []
        for t in parsed_doc.tables:
            if getattr(t, "image_png_bytes", None):
                p = _table_image_path(document_id, t.table_index)
                try:
                    upload_file(_settings.SUPABASE_STORAGE_BUCKET, p, t.image_png_bytes, "image/png")
                    table_image_paths[t.table_index] = p
                    bbox = None
                    if t.bbox:
                        bbox = {"x1": t.bbox.x1, "y1": t.bbox.y1,
                                "x2": t.bbox.x2, "y2": t.bbox.y2}
                    table_image_records.append({
                        "table_index": t.table_index,
                        "page_number": t.page_number,
                        "bbox": bbox,
                        "storage_path": p,
                        "storage_bucket": _settings.SUPABASE_STORAGE_BUCKET,
                        "caption": t.caption or f"Table {t.table_index}",
                        "ocr_text": t.raw_text or "",
                    })
                except Exception as exc:
                    logger.warning("[%s] table crop upload failed (%d): %s", document_id, t.table_index, exc)

        stored_ids = store_chunks(
            document_id=document_id,
            document_type=router_result.document_type,
            chunks=chunks,
            embeddings=embeddings,
            parsed_doc=parsed_doc,
            legal_clauses=legal_clauses,
            clause_embeddings=embeddings if legal_clauses else None,
            table_image_paths=table_image_paths,
            table_embeddings=table_embeddings if len(table_embeddings) > 0 else None,
        )

        # Stage 5a-ext: insert table child row-windows into table_chunk_store.
        # Pairing: stored_ids["table_store"] is the list of table_store UUIDs in
        # table_index order (returned by _store_tables via RETURNING id).  Each
        # TableRowChunk carries .table_index which maps to position in that list.
        # We build a dict {table_index → table_store_uuid} and pair each child.
        # Gated on TABLE_CHILD_SEARCH_ENABLED; non-fatal if it fails.
        from app.config import settings as _cfg
        if _cfg.TABLE_CHILD_SEARCH_ENABLED and table_child_chunks and len(table_child_embeddings) > 0:
            try:
                from app.db.repositories.table_chunk_store import insert_table_chunks
                import json as _json

                parent_ids = stored_ids.get("table_store", [])
                # Build mapping: position in parsed_doc.tables → table_store UUID
                # parsed_doc.tables is in the same order that _store_tables inserts
                # (and RETURNING id returns rows in insert order).
                table_index_to_uuid: dict[int, str] = {
                    t.table_index: parent_ids[i]
                    for i, t in enumerate(parsed_doc.tables)
                    if i < len(parent_ids)
                }

                child_rows: list[tuple] = []
                for child, emb in zip(table_child_chunks, table_child_embeddings):
                    table_uuid = table_index_to_uuid.get(child.table_index)
                    if table_uuid is None:
                        # Parent was not stored (e.g. table had no rows → skipped)
                        continue
                    child_rows.append((
                        document_id,
                        table_uuid,
                        child.table_index,
                        child.chunk_index,
                        child.row_start,
                        child.row_end,
                        child.serialized_text,
                        child.page_number,
                        emb.tolist(),
                        _json.dumps(child.chunk_metadata),
                    ))

                if child_rows:
                    insert_table_chunks(child_rows)
                    logger.info(
                        "[%s] Stored %d table child chunks in table_chunk_store",
                        document_id, len(child_rows),
                    )
            except Exception as _tc_exc:
                logger.warning(
                    "[%s] table_chunk_store insert failed (non-fatal): %s",
                    document_id, _tc_exc,
                )

        # Stage 5b: write image OCR content into the correct store and update stored_in.
        # Runs after store_chunks() so the regular-chunk clear doesn't wipe these rows.
        if parsed_doc.images:
            try:
                store_image_derived_chunks(document_id)
            except Exception as _img_store_exc:
                logger.warning("[%s] store_image_derived_chunks failed (non-fatal): %s",
                               document_id, _img_store_exc)

        # Stage 5c: register table crop images in image_store.
        # content_type='table', stored_in='table_store' — the table data is already
        # in table_store from store_chunks(); we just need the image_store record.
        if table_image_records:
            try:
                _ti_texts = [
                    (r["caption"] or "") + ("\n" + r["ocr_text"][:200] if r["ocr_text"] else "")
                    for r in table_image_records
                ]
                _ti_embs = embed_passages(_ti_texts)
                store_table_crop_images(document_id, table_image_records, _ti_embs)
            except Exception as _ti_exc:
                logger.warning("[%s] table crop image_store registration failed (non-fatal): %s",
                               document_id, _ti_exc)

        stage_times["storing"] = time.monotonic() - t0
        job_repo.update_job(
            job_id, "storing", progress=100,
            processed_chunks=total_units,
            stage_timing=("storing", stage_times["storing"]),
        )
        doc_repo.update_status(document_id, "storing", stored_at=True)

        # ── Stage 6: GRAPH (multi-PDF connections + full GraphRAG, best-effort) ──
        # Unified stage-6 helper handles both the lightweight legacy path
        # (GRAPHRAG_ENABLED=False) and the full GraphRAG path (GRAPHRAG_ENABLED=True).
        # Entirely non-fatal: a down/disabled Neo4j logs and continues.
        job_repo.update_job(job_id, "graph", progress=0)
        t0 = time.monotonic()
        try:
            from app.services.graph_build_service import run_graph_stage
            run_graph_stage(
                document_id=document_id,
                parsed_doc=parsed_doc,
                chunks=chunks,
                legal_clauses=legal_clauses,
                router_result=router_result,
                stored_ids=stored_ids,
                storage_path=storage_path,
            )
        except Exception as graph_exc:
            logger.warning("[%s] Graph stage failed (non-fatal): %s", document_id, graph_exc)
        job_repo.update_job(
            job_id, "graph", progress=100,
            stage_timing=("graph", time.monotonic() - t0),
        )

        # ── DONE ──────────────────────────────────────────────
        job_repo.update_job(job_id, "done", progress=100)
        doc_repo.update_status(document_id, "completed", completed_at=True)

        logger.info(
            "[%s] Pipeline complete. Times: %s",
            document_id,
            {k: f"{v:.1f}s" for k, v in stage_times.items()},
        )

        # Remove local temp copy (original stays in Supabase Storage)
        if temp_file and temp_file.exists():
            temp_file.unlink()

        return {
            "document_id": document_id,
            "document_type": router_result.document_type,
            "chunks_stored": total_units,
            "stage_times": stage_times,
        }

    except Exception as exc:
        err_tb = traceback.format_exc()
        logger.error("[%s] Pipeline failed: %s\n%s", document_id, exc, err_tb)

        current_stage = _get_current_stage(job_id)
        job_repo.update_job(
            job_id, "error",
            error_message=str(exc),
            error_traceback=err_tb[:2000],
        )
        doc_repo.update_status(
            document_id, "failed",
            error_stage=current_stage,
            error_message=str(exc)[:500],
        )

        if temp_file and temp_file.exists():
            temp_file.unlink()

        # Only retry transient errors (network blips, temporary DB issues).
        # Permanent errors (file not found, auth denied) will never succeed on retry.
        if not _is_permanent_error(exc) and self.request.retries < self.max_retries:
            raise self.retry(exc=exc)

        raise


def _is_permanent_error(exc: Exception) -> bool:
    """Returns True for errors that retrying will never fix (file missing, auth denied)."""
    try:
        # storage3 StorageException stores the response dict as args[0]
        if exc.args:
            info = exc.args[0]
            if isinstance(info, dict):
                status = info.get("statusCode") or info.get("status_code")
                if status and int(status) in (400, 401, 403, 404):
                    return True
                if "not_found" in str(info.get("error", "")).lower():
                    return True
    except Exception:
        pass
    exc_str = str(exc).lower()
    return "not_found" in exc_str or "object not found" in exc_str


def _prescan_pages(local_path: str) -> list[dict]:
    """Fast PyMuPDF pass: per-page image count + char count, before Docling.
    Cheap (~ms/page) and gives the UI an immediate workload map so a long parse
    is explainable in real time. Returns [] if PyMuPDF is unavailable."""
    import fitz  # PyMuPDF
    pages: list[dict] = []
    pdf = fitz.open(local_path)
    try:
        for i, page in enumerate(pdf):
            text = page.get_text() or ""
            pages.append({
                "page": i + 1,
                "images": len(page.get_images(full=True)),
                "chars": len(text),
                "est_words": len(text.split()),
            })
    finally:
        pdf.close()
    return pages


def _build_page_breakdown(parsed_doc) -> list[dict]:
    """Accurate per-page map from the Docling result: text blocks, tables and
    images on each page. Used by the parsing detail panel after parsing done."""
    from collections import defaultdict
    blocks = defaultdict(int)
    words = defaultdict(int)
    for b in getattr(parsed_doc, "text_blocks", []) or []:
        blocks[b.page_number] += 1
        words[b.page_number] += getattr(b, "token_count", 0) or len((b.text or "").split())
    tables = defaultdict(int)
    for t in getattr(parsed_doc, "tables", []) or []:
        tables[t.page_number] += 1
    images = defaultdict(int)
    for im in getattr(parsed_doc, "images", []) or []:
        images[im.page_number] += 1

    total = parsed_doc.page_count or (max([*blocks, *tables, *images], default=0))
    return [
        {
            "page": p,
            "blocks": blocks.get(p, 0),
            "tables": tables.get(p, 0),
            "images": images.get(p, 0),
            "est_words": words.get(p, 0),
        }
        for p in range(1, (total or 0) + 1)
    ]


def _build_graph_inputs(parsed_doc, document_id: str, filename: str, doc_type: str) -> tuple[dict, list]:
    """Pure helper: assemble the Document metadata + extracted entities for the
    multi-PDF graph. Entities come from the document's raw text (capped) via
    entity_service. Does not touch Neo4j — returns inputs for graph_service."""
    from app.services import entity_service

    doc_meta = {"doc_id": document_id, "filename": filename or "", "doc_type": doc_type or ""}
    raw_text = (getattr(parsed_doc, "raw_text", "") or "")[:20000]
    entities = entity_service.extract_entities(raw_text) if raw_text.strip() else []
    return doc_meta, entities


def _build_one_image_record(img, document_id: str, bucket: str, prefilter=None):
    """Pre-filter + (conditional) OCR/VLM + upload for a SINGLE extracted image.

    Returns (record, embed_text) or None when the image must be skipped
    (e.g. its upload failed). Per-image failures are non-fatal.

    Steps:
    1. Pre-filter (image_prefilter): decides SKIP / OCR_ONLY / VLM_PROCESSED.
       OCR runs INSIDE the prefilter, and only after the Stage-1 technical filter
       passes, so junk images cost neither OCR nor VLM.
    2. VLM analysis (image_analysis_service.analyze_image) ONLY when the decision
       is VLM_PROCESSED. SKIPPED / OCR_ONLY images never invoke the VLM.
    3. Upload PNG to Supabase Storage (skip image on failure) — every kept image
       is uploaded so it remains viewable/auditable in image_store.
    4. Build record dict incl. the tracking fields (processing_status, skip_reason,
       filter_stage, image_type).
    """
    from app.services.ocr_service import ocr_image
    from app.services.image_analysis_service import analyze_image
    from app.services.image_prefilter import ImagePrefilter, STATUS_VLM, STATUS_OCR_ONLY

    if prefilter is None:
        prefilter = ImagePrefilter()

    # Step 1: pre-filter (OCR runs inside, only if Stage 1 passes)
    decision, raw_ocr = prefilter.evaluate(img.png_bytes, lambda: ocr_image(img.png_bytes))

    # Step 2: VLM ONLY when the decision says so
    if decision.run_vlm:
        try:
            analysis = analyze_image(img.png_bytes, raw_ocr)
        except Exception as exc:
            logger.warning("[%s] analyze_image failed (img %d): %s", document_id, img.image_index, exc)
            analysis = {
                "structured_content": raw_ocr, "vlm_ocr_text": "",
                "detected_store": "image_store", "confidence": 0.0,
                "reason_for_store_selection": "analyze failed", "content_type": "figure",
            }
    else:
        # SKIPPED or OCR_ONLY — no VLM. Keep OCR text for OCR_ONLY; figures stay
        # in image_store (detected_store='image_store' → not routed).
        sc = raw_ocr if decision.processing_status == STATUS_OCR_ONLY else ""
        analysis = {
            "structured_content": sc, "vlm_ocr_text": "",
            "detected_store": "image_store", "confidence": 0.0,
            "reason_for_store_selection": decision.skip_reason or "pre-filtered (no VLM)",
            "content_type": ("text" if decision.processing_status == STATUS_OCR_ONLY else "figure"),
        }

    # Step 3: upload PNG (every kept image — even skipped — for audit/display)
    path = f"images/{document_id}/{img.image_index}.png"
    try:
        upload_file(bucket, path, img.png_bytes, "image/png")
    except Exception as exc:
        logger.warning("[%s] image upload failed (img %d): %s", document_id, img.image_index, exc)
        return None

    # Step 4: build record
    bbox = None
    if img.bbox:
        bbox = {"x1": img.bbox.x1, "y1": img.bbox.y1, "x2": img.bbox.x2, "y2": img.bbox.y2}

    structured_content = analysis["structured_content"]
    record = {
        "image_index": img.image_index,
        "page_number": img.page_number,
        "bbox": bbox,
        "storage_path": path,
        "storage_bucket": bucket,
        "mime_type": "image/png",
        "width": img.width,
        "height": img.height,
        "ocr_text": raw_ocr,
        "vlm_ocr_text": analysis.get("vlm_ocr_text", ""),
        "structured_content": structured_content,
        "content_type": analysis["content_type"],
        "detected_store": analysis["detected_store"],
        "image_metadata": {
            "confidence": analysis["confidence"],
            "reason_for_store_selection": analysis["reason_for_store_selection"],
            "prefilter": decision.features,
        },
        # ── pre-filter tracking columns ──
        "processing_status": decision.processing_status,
        "skip_reason": decision.skip_reason,
        "filter_stage": decision.filter_stage,
        "image_type": decision.image_type,
    }
    embed_text = (
        (structured_content or raw_ocr or f"image page {img.page_number}").strip()
        or f"image page {img.page_number}"
    )
    return record, embed_text


def _build_image_records(parsed_doc, document_id: str, bucket: str) -> tuple[list, list]:
    """Batch variant: pre-filter + (conditional) OCR/VLM + upload every image.
    Returns (records, embed_texts). Thin wrapper over _build_one_image_record
    (kept for callers that store in one shot)."""
    from app.services.image_prefilter import ImagePrefilter
    prefilter = ImagePrefilter()   # one per doc (duplicate detection state)
    records: list = []
    embed_texts: list = []
    for img in parsed_doc.images:
        res = _build_one_image_record(img, document_id, bucket, prefilter)
        if res is None:
            continue
        rec, txt = res
        records.append(rec)
        embed_texts.append(txt)
    return records, embed_texts


def _get_current_stage(job_id: str) -> str:
    try:
        from app.db.connection import get_db
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT current_stage FROM manthan_rag_working.ingestion_jobs WHERE id = %s",
                    (job_id,),
                )
                row = cur.fetchone()
                return row[0] if row else "unknown"
    except Exception:
        return "unknown"
