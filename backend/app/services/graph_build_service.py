"""
Graph build service — Feature 1.3 GraphRAG.

build_document_graph():
    Per-chunk entity + relationship extraction → Neo4j upsert.
    Bounded by GRAPHRAG_MAX_CHUNKS_PER_DOC; beyond cap falls back to doc-level extraction.
    Uses a worker-side ThreadPoolExecutor for concurrent Gemma calls.

assemble_chunk_records():
    Bridges Postgres stored_ids (UUIDs per store, insertion-ordered) to chunk
    text/metadata from ParsedDocument + chunk/clause lists. This is the critical
    pg_id → Chunk-node bridge.

run_graph_stage():
    UNIFIED stage-6 helper called from BOTH ingestion_orchestrator (monolith) and
    ingestion_tasks.chunk_embed_store_task. Placed here to avoid circular imports
    (graph_build_service has no dependency on ingestion_orchestrator).
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING

from app.config import settings

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


# ── assemble_chunk_records ────────────────────────────────────────────────────

def assemble_chunk_records(
    parsed_doc,
    chunks: list,
    legal_clauses,
    router_result,
    stored_ids: dict,
) -> list[dict]:
    """Build the list of chunk records that bridge Postgres UUIDs to chunk text.

    Each record:
        {store, chunk_index, pg_id, page_number, section_title, text}

    stored_ids is dict[str, list[str]] returned by store_chunks():
        "vector_store"   → UUIDs in insertion order (mirrors chunks list)
        "clause_store"   → UUIDs (mirrors legal_clauses list)
        "document_store" → UUIDs (mirrors chunks for research docs)
        "table_store"    → UUIDs (mirrors parsed_doc.tables)

    Mapping rules:
      legal   → clause_store, paired with legal_clauses by index
      research → document_store, paired with chunks by index
      else    → vector_store, paired with chunks by index
    """
    doc_type = getattr(router_result, "document_type", "") or ""
    records: list[dict] = []

    if doc_type == "legal" and legal_clauses:
        pg_ids = stored_ids.get("clause_store", [])
        for i, clause in enumerate(legal_clauses):
            if i >= len(pg_ids):
                break
            records.append({
                "store": "clause_store",
                "chunk_index": i,
                "pg_id": pg_ids[i],
                "page_number": getattr(clause, "page_number", None),
                "section_title": getattr(clause, "clause_type", None),
                "text": (getattr(clause, "clause_text", "") or "").strip(),
            })
    elif doc_type == "research":
        pg_ids = stored_ids.get("document_store", [])
        for i, chunk in enumerate(chunks):
            if i >= len(pg_ids):
                break
            records.append({
                "store": "document_store",
                "chunk_index": i,
                "pg_id": pg_ids[i],
                "page_number": getattr(chunk, "page_number", None),
                "section_title": getattr(chunk, "section_title", None),
                "text": (getattr(chunk, "chunk_text", "") or "").strip(),
            })
    else:
        pg_ids = stored_ids.get("vector_store", [])
        for i, chunk in enumerate(chunks):
            if i >= len(pg_ids):
                break
            records.append({
                "store": "vector_store",
                "chunk_index": i,
                "pg_id": pg_ids[i],
                "page_number": getattr(chunk, "page_number", None),
                "section_title": getattr(chunk, "section_title", None),
                "text": (getattr(chunk, "chunk_text", "") or "").strip(),
            })

    return records


# ── _extract_for_chunk (worker function for ThreadPoolExecutor) ───────────────

def _extract_for_chunk(record: dict, max_entities: int) -> tuple[dict, dict]:
    """Extract graph elements for a single chunk. Returns (record, graph_elements)."""
    from app.services.graph_extraction_service import extract_graph_elements
    elements = extract_graph_elements(record["text"], max_entities=max_entities)
    return record, elements


# ── build_document_graph ──────────────────────────────────────────────────────

def build_document_graph(
    document_id: str,
    doc_meta: dict,
    chunk_records: list[dict],
) -> dict:
    """Extract graph elements and upsert Chunk nodes for each chunk record.

    chunk_records: list of {store, chunk_index, pg_id, page_number, section_title, text}
    doc_meta: {filename, doc_type}

    Returns counts {entities_total, relationships_total, chunks_processed}.
    Non-fatal: any exception logs and returns zeroed counts.
    """
    if not chunk_records:
        return {"entities_total": 0, "relationships_total": 0, "chunks_processed": 0}

    try:
        from app.services import graph_service
        from app.services.entity_service import canonicalize

        max_chunks = settings.GRAPHRAG_MAX_CHUNKS_PER_DOC
        extract_per_chunk = settings.GRAPHRAG_EXTRACT_PER_CHUNK
        max_entities = settings.GRAPHRAG_ENTITIES_PER_CHUNK
        concurrency = settings.GRAPHRAG_EXTRACT_CONCURRENCY

        # Determine if we exceed the per-doc cap
        if len(chunk_records) > max_chunks:
            logger.info(
                "[%s] %d chunks > GRAPHRAG_MAX_CHUNKS_PER_DOC=%d — falling back to doc-level extraction",
                document_id, len(chunk_records), max_chunks,
            )
            extract_per_chunk = False

        entities_total = 0
        relationships_total = 0
        chunks_processed = 0
        t0 = time.monotonic()

        if extract_per_chunk:
            # ── Per-chunk extraction (parallel) ───────────────────────────────
            results: list[tuple[dict, dict]] = []

            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = {
                    pool.submit(_extract_for_chunk, rec, max_entities): rec
                    for rec in chunk_records
                }
                for fut in as_completed(futures):
                    try:
                        rec, elements = fut.result()
                        results.append((rec, elements))
                    except Exception as exc:
                        logger.warning("[%s] chunk extraction future failed: %s", document_id, exc)

            for rec, elements in results:
                entities = elements.get("entities", [])
                relationships = elements.get("relationships", [])

                # Canonicalize entity names
                canon_entities = []
                for e in entities:
                    name = e.get("name", "").strip()
                    if not name:
                        continue
                    canon_entities.append({
                        "name": name,
                        "key": canonicalize(name),
                        "type": e.get("type", "misc"),
                        "description": e.get("description", ""),
                    })

                canon_rels = []
                for r in relationships:
                    src_key = canonicalize(r.get("source", ""))
                    tgt_key = canonicalize(r.get("target", ""))
                    if src_key and tgt_key:
                        canon_rels.append({
                            "source_key": src_key,
                            "target_key": tgt_key,
                            "type": r.get("type", "RELATES_TO"),
                            "description": r.get("description", ""),
                        })

                graph_service.upsert_chunk_graph(
                    document_id=document_id,
                    store=rec["store"],
                    chunk_index=rec["chunk_index"],
                    pg_id=rec["pg_id"],
                    page_number=rec.get("page_number"),
                    section_title=rec.get("section_title"),
                    text_preview=rec["text"][:200],
                    entities=canon_entities,
                    relationships=canon_rels,
                )

                entities_total += len(canon_entities)
                relationships_total += len(canon_rels)
                chunks_processed += 1

        else:
            # ── Doc-level fallback: extract once from full text ────────────────
            from app.services.graph_extraction_service import extract_graph_elements

            full_text = " ".join(
                rec["text"] for rec in chunk_records if rec.get("text")
            )[:8000]

            elements = extract_graph_elements(full_text, max_entities=max_entities * 2)
            entities = elements.get("entities", [])
            relationships = elements.get("relationships", [])

            canon_entities = []
            for e in entities:
                name = e.get("name", "").strip()
                if not name:
                    continue
                canon_entities.append({
                    "name": name,
                    "key": canonicalize(name),
                    "type": e.get("type", "misc"),
                    "description": e.get("description", ""),
                })

            canon_rels = []
            for r in relationships:
                src_key = canonicalize(r.get("source", ""))
                tgt_key = canonicalize(r.get("target", ""))
                if src_key and tgt_key:
                    canon_rels.append({
                        "source_key": src_key,
                        "target_key": tgt_key,
                        "type": r.get("type", "RELATES_TO"),
                        "description": r.get("description", ""),
                    })

            # Upsert each chunk record (no per-chunk extraction — use doc-level entities)
            for rec in chunk_records:
                graph_service.upsert_chunk_graph(
                    document_id=document_id,
                    store=rec["store"],
                    chunk_index=rec["chunk_index"],
                    pg_id=rec["pg_id"],
                    page_number=rec.get("page_number"),
                    section_title=rec.get("section_title"),
                    text_preview=rec["text"][:200],
                    entities=canon_entities,
                    relationships=canon_rels,
                )
                chunks_processed += 1

            entities_total = len(canon_entities)
            relationships_total = len(canon_rels)

        elapsed = time.monotonic() - t0
        logger.info(
            "[%s] Graph build complete: %d chunks, %d entities, %d relationships in %.1fs",
            document_id, chunks_processed, entities_total, relationships_total, elapsed,
        )
        return {
            "entities_total": entities_total,
            "relationships_total": relationships_total,
            "chunks_processed": chunks_processed,
        }

    except Exception as exc:
        logger.warning("[%s] build_document_graph failed (non-fatal): %s", document_id, exc)
        return {"entities_total": 0, "relationships_total": 0, "chunks_processed": 0}


# ── run_graph_stage (UNIFIED stage-6 helper) ─────────────────────────────────

def run_graph_stage(
    document_id: str,
    parsed_doc,
    chunks: list,
    legal_clauses,
    router_result,
    stored_ids: dict,
    storage_path: str = "",
) -> None:
    """UNIFIED stage-6 graph helper.

    Called from BOTH:
    - ingestion_orchestrator.ingest_document (monolith, INGESTION_STAGED_ENABLED=False)
    - ingestion_tasks.chunk_embed_store_task (staged path, INGESTION_STAGED_ENABLED=True)

    When GRAPHRAG_ENABLED=True AND graph is available:
      1. ensure_schema() (idempotent)
      2. clear_document_graph() (re-ingest safety)
      3. assemble_chunk_records()
      4. build_document_graph()
      5. legacy upsert_document + upsert_entities (for graph_expanded_chunks compatibility)
      6. set Redis dirty flag + enqueue recompute_communities_task

    When GRAPHRAG_ENABLED=False:
      Fall back to the existing lightweight _build_graph_inputs + upsert_entities path
      so nothing regresses.

    Non-fatal: any exception logs and continues.
    """
    from app.services import graph_service

    if not graph_service.is_available():
        logger.info("[%s] Graph stage skipped (neo4j unavailable)", document_id)
        return

    graph_filename = (
        getattr(router_result, "doc_title", None)
        or parsed_doc.metadata.get("title")
        or (storage_path.split("/")[-1] if storage_path else "")
        or ""
    )
    doc_type = getattr(router_result, "document_type", "") or ""

    if not settings.GRAPHRAG_ENABLED:
        # ── Legacy lightweight path (unchanged behaviour) ──────────────────────
        try:
            from app.services.ingestion_orchestrator import _build_graph_inputs
            doc_meta, entities = _build_graph_inputs(
                parsed_doc, document_id, graph_filename, doc_type,
            )
            graph_service.upsert_document(**doc_meta)
            graph_service.upsert_entities(document_id, entities)
            logger.info("[%s] Graph (legacy): linked %d entities", document_id, len(entities))
        except Exception as exc:
            logger.warning("[%s] Legacy graph stage failed (non-fatal): %s", document_id, exc)
        return

    # ── Full GraphRAG path ─────────────────────────────────────────────────────
    try:
        # 1. Ensure schema (idempotent, cached after first call)
        graph_service.ensure_schema()

        # 2. Clear previous graph for this document (re-ingest safety)
        graph_service.clear_document_graph(document_id)

        # 3. Keep legacy Document node + doc-level MENTIONS for graph_expanded_chunks
        graph_service.upsert_document(
            doc_id=document_id,
            filename=graph_filename,
            doc_type=doc_type,
        )

        # 4. Assemble chunk records (pg_id bridge)
        chunk_records = assemble_chunk_records(
            parsed_doc, chunks, legal_clauses, router_result, stored_ids,
        )
        logger.info("[%s] Graph: assembled %d chunk records", document_id, len(chunk_records))

        # 5. Build full graph (chunk nodes + entity relations)
        doc_meta_graph = {"filename": graph_filename, "doc_type": doc_type}
        counts = build_document_graph(document_id, doc_meta_graph, chunk_records)

        # 6. Also upsert doc-level entity MENTIONS for legacy expander compatibility
        #    Extract entities from full text for the doc-level MENTIONS edge
        try:
            from app.services.ingestion_orchestrator import _build_graph_inputs
            _, legacy_entities = _build_graph_inputs(
                parsed_doc, document_id, graph_filename, doc_type,
            )
            if legacy_entities:
                graph_service.upsert_entities(document_id, legacy_entities)
        except Exception as _leg_exc:
            logger.debug("[%s] Legacy entity upsert skipped: %s", document_id, _leg_exc)

        # 7. Signal community recompute (debounced, async)
        _signal_community_recompute(document_id)

        logger.info(
            "[%s] Graph stage complete: chunks=%d entities=%d rels=%d",
            document_id,
            counts["chunks_processed"],
            counts["entities_total"],
            counts["relationships_total"],
        )

    except Exception as exc:
        logger.warning("[%s] Graph stage failed (non-fatal): %s", document_id, exc)


def _signal_community_recompute(document_id: str) -> None:
    """Set Redis dirty flag and enqueue throttled recompute_communities_task."""
    try:
        import redis as _redis
        from app.config import settings as _cfg
        r = _redis.from_url(_cfg.REDIS_URL, decode_responses=True)
        dirty_key = "graphrag:community:dirty_docs"
        ts_key = "graphrag:community:last_build_ts"
        r.incr(dirty_key)
        r.expire(dirty_key, 86400)  # expire after 1 day as safety

        dirty_count = int(r.get(dirty_key) or 0)
        last_build_ts = float(r.get(ts_key) or 0.0)
        import time as _time
        now = _time.time()
        elapsed = now - last_build_ts

        min_interval = _cfg.GRAPHRAG_COMMUNITY_MIN_INTERVAL_SEC
        dirty_threshold = _cfg.GRAPHRAG_COMMUNITY_DIRTY_DOCS

        should_enqueue = (
            elapsed >= min_interval
            or dirty_count >= dirty_threshold
        )

        if should_enqueue:
            from app.core.background_tasks import celery_app
            celery_app.send_task(
                "app.services.community_service.recompute_communities_task",
                kwargs={"document_id": document_id},
            )
            logger.info(
                "[%s] Enqueued recompute_communities_task (dirty=%d elapsed=%.0fs)",
                document_id, dirty_count, elapsed,
            )
        else:
            logger.debug(
                "[%s] Community recompute deferred (dirty=%d elapsed=%.0fs < interval=%ds)",
                document_id, dirty_count, elapsed, min_interval,
            )
    except Exception as exc:
        logger.debug("Community recompute signal failed (non-fatal): %s", exc)
