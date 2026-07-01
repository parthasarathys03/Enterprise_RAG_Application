import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Optional

import numpy as np

from app.db.connection import get_db
from app.services.embedding_service import embed_query as _embed_query

logger = logging.getLogger(__name__)

RETRIEVAL_TOP_K_PER_STORE = 15

ALL_STORE_KEYS = ["vector", "clause", "research", "table", "image"]

# Below this intent confidence we don't trust the narrowed store set — search all
# stores instead (recall-safe). At/above it, honor the intent's minimal set so a
# confident single-content query (e.g. a table question) hits only that store.
INTENT_CONFIDENCE_THRESHOLD = 0.5


def _select_stores(document_types, use_intent: bool, intent: dict | None) -> dict:
    """Decide which stores to search. Explicit document_types win; otherwise a
    confident intent dict ({"stores": [...], "confidence": float}) narrows;
    otherwise search all (recall-safe)."""
    if document_types:
        return {
            "vector": any(dt in document_types for dt in ["policy", "entity", "financial"]),
            "clause": "legal" in document_types,
            "research": "research" in document_types,
            "table": "financial" in document_types,
            "image": any(dt in document_types for dt in ["policy", "financial", "research"]),
        }
    if use_intent and intent and intent.get("confidence", 0.0) >= INTENT_CONFIDENCE_THRESHOLD:
        stores = set(intent.get("stores") or ALL_STORE_KEYS)
        return {s: (s in stores) for s in ALL_STORE_KEYS}
    # No types, and intent absent or low-confidence → recall-safe: search all.
    return {s: True for s in ALL_STORE_KEYS}


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    text: str
    store_type: str  # 'vector' | 'clause' | 'research' | 'table'
    distance: float  # cosine distance (lower = more similar)
    document_filename: str = ""
    document_type: str = ""
    relevance_score: float = 0.0  # populated by reranker
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    clause_type: Optional[str] = None
    risk_level: Optional[str] = None
    chunk_type: Optional[str] = None
    source_doi: Optional[str] = None
    table_markdown: Optional[str] = None
    image_storage_path: Optional[str] = None
    caption: Optional[str] = None
    ocr_text: Optional[str] = None
    bbox: Optional[dict] = None          # {x1,y1,x2,y2} region in the source PDF
    pdf_storage_path: Optional[str] = None  # original PDF path in the bucket
    pdf_bucket: Optional[str] = None


def retrieve(
    query: str,
    document_types: Optional[list] = None,
    document_id: Optional[str] = None,
    top_k_per_store: int = RETRIEVAL_TOP_K_PER_STORE,
    use_intent: bool = True,
    intent: Optional[dict] = None,
) -> list:
    """Embed query, retrieve from the relevant stores, return sorted by distance.
    Store selection: explicit document_types > query intent > all (recall-safe)."""
    try:
        query_embedding = _embed_query(query)
    except Exception as e:
        logger.error("Failed to embed query: %s", e)
        raise

    if not document_types and use_intent and intent is None:
        try:
            from app.services.intent_service import classify_intent
            intent = classify_intent(query)
        except Exception as e:
            logger.warning("Intent classification failed (%s) — searching all stores", e)

    flags = _select_stores(document_types, use_intent, intent)

    store_queries = {
        "vector": _query_vector_store,
        "clause": _query_clause_store,
        "research": _query_document_store,
        "table": _query_table_store,
        "image": _query_image_store,
    }

    # Fan out the per-store searches concurrently. They were previously run
    # sequentially on one connection, so each store's network round-trip to
    # Supabase (ap-south-1) added up serially. Each store now gets its own pooled
    # connection (pool maxconn=20, so ≤5 concurrent is safe) and they overlap —
    # total search latency drops to roughly the slowest single store.
    active = [(k, fn) for k, fn in store_queries.items() if flags.get(k)]

    results: list = []
    if active:
        with ThreadPoolExecutor(max_workers=len(active)) as ex:
            futures = [
                ex.submit(
                    _run_store_query, k, fn,
                    query_embedding, document_types, document_id, top_k_per_store,
                )
                for k, fn in active
            ]
            for f in futures:
                results.extend(f.result())

    results.sort(key=lambda c: c.distance)
    return results


def _run_store_query(store_key, query_fn, query_embedding, document_types, document_id, top_k):
    """Run a single store query on its OWN pooled connection so stores search in
    parallel. Per-store failures are isolated — one empty/broken store must not
    wipe out results from the others."""
    try:
        with get_db() as conn:
            return query_fn(conn, query_embedding, document_types, document_id, top_k)
    except Exception as exc:
        logger.warning("Store '%s' query failed (skipping): %s", store_key, exc)
        return []


def balanced_pool(results: list, per_store_cap: int = 8) -> list:
    """Take the closest `per_store_cap` chunks from EACH store_type so no store
    is starved by another store's (incomparable) raw cosine distances. Dedups
    by chunk_id; returns the union sorted by distance ascending."""
    by_store: dict[str, list] = {}
    for c in results:
        by_store.setdefault(c.store_type, []).append(c)

    pool: list = []
    seen: set = set()
    for chunks in by_store.values():
        for c in sorted(chunks, key=lambda x: x.distance)[:per_store_cap]:
            if c.chunk_id in seen:
                continue
            seen.add(c.chunk_id)
            pool.append(c)
    pool.sort(key=lambda c: c.distance)
    return pool


def rrf_merge(results: list, k: int = 60) -> list:
    """Reciprocal Rank Fusion across stores: rank each store's chunks by distance,
    score = 1/(k+rank). Makes cross-store ordering fair by RANK, not raw distance.
    Sets relevance_score and returns sorted by it (descending)."""
    by_store: dict[str, list] = {}
    for c in results:
        by_store.setdefault(c.store_type, []).append(c)

    for chunks in by_store.values():
        for rank, c in enumerate(sorted(chunks, key=lambda x: x.distance), start=1):
            c.relevance_score = 1.0 / (k + rank)
    return sorted(results, key=lambda c: c.relevance_score, reverse=True)


def graph_expanded_chunks(
    query: str,
    primary_results: list,
    document_types: Optional[list] = None,
    max_related_docs: int = 5,
    per_doc_top_k: int = 5,
) -> list:
    """Expand retrieval to documents CONNECTED via the multi-PDF entity graph.

    Extract the query's entities → ask the graph for documents that mention them →
    pull those documents' top chunks (that aren't already in `primary_results`).
    Returns the extra chunks for merging into the rerank pool.

    Degradation-safe: returns [] when Neo4j is disabled/unreachable, the query has
    no entities, or anything errors — the caller then behaves exactly as Phase 3.
    """
    from app.services import graph_service

    if not graph_service.is_available():
        return []
    try:
        from app.services.entity_service import extract_entities

        entity_names = [e["name"] for e in extract_entities(query, max_entities=10)]
        if not entity_names:
            return []

        present_docs = {c.document_id for c in primary_results}
        related = [
            d for d in graph_service.related_documents(entity_names, limit=max_related_docs)
            if d not in present_docs
        ]
        if not related:
            return []

        seen_chunk_ids = {c.chunk_id for c in primary_results}
        extra: list = []
        for doc_id in related:
            # use_intent=False: we already know which doc to pull from.
            doc_chunks = retrieve(
                query,
                document_types=document_types,
                document_id=doc_id,
                top_k_per_store=per_doc_top_k,
                use_intent=False,
            )
            for c in doc_chunks:
                if c.chunk_id not in seen_chunk_ids:
                    seen_chunk_ids.add(c.chunk_id)
                    extra.append(c)
        logger.info("graph expansion: %d related docs → %d extra chunks", len(related), len(extra))
        return extra
    except Exception as exc:
        logger.warning("graph expansion failed (non-fatal): %s", exc)
        return []


def _emb_str(embedding: np.ndarray) -> str:
    return "[" + ",".join(str(x) for x in embedding.tolist()) + "]"


def _type_filter(document_types: Optional[list], alias: str = "dr") -> tuple:
    if not document_types:
        return "", []
    placeholders = ", ".join(["%s"] * len(document_types))
    return f"AND {alias}.document_type IN ({placeholders})", list(document_types)


def _doc_filter(document_id: Optional[str], table_alias: str) -> tuple:
    if not document_id:
        return "", []
    return f"AND {table_alias}.document_id = %s", [document_id]


def _query_vector_store(conn, embedding: np.ndarray, document_types, document_id, top_k: int) -> list:
    type_sql, type_params = _type_filter(document_types)
    doc_sql, doc_params = _doc_filter(document_id, "vs")
    emb = _emb_str(embedding)

    sql = f"""
        SELECT
            vs.id::text, vs.document_id::text, vs.chunk_text,
            vs.page_number, vs.section_title,
            (vs.embedding <=> %s::vector) AS distance,
            dr.original_filename, dr.document_type,
            dr.storage_path, dr.storage_bucket, vs.bbox
        FROM manthan_rag_working.vector_store vs
        JOIN manthan_rag_working.document_registry dr ON dr.id = vs.document_id
        WHERE dr.status = 'completed'
        {type_sql} {doc_sql}
        ORDER BY vs.embedding <=> %s::vector
        LIMIT %s
    """
    params = [emb] + type_params + doc_params + [emb, top_k]

    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    return [
        RetrievedChunk(
            chunk_id=r[0], document_id=r[1], text=r[2],
            page_number=r[3], section_title=r[4],
            distance=float(r[5]),
            document_filename=r[6], document_type=r[7],
            pdf_storage_path=r[8], pdf_bucket=r[9], bbox=r[10],
            store_type="vector",
        )
        for r in rows
    ]


def _query_clause_store(conn, embedding: np.ndarray, document_types, document_id, top_k: int) -> list:
    type_sql, type_params = _type_filter(document_types)
    doc_sql, doc_params = _doc_filter(document_id, "cs")
    emb = _emb_str(embedding)

    sql = f"""
        SELECT
            cs.id::text, cs.document_id::text, cs.clause_text,
            cs.page_number, cs.clause_type, cs.risk_level,
            (cs.embedding <=> %s::vector) AS distance,
            dr.original_filename, dr.document_type,
            dr.storage_path, dr.storage_bucket
        FROM manthan_rag_working.clause_store cs
        JOIN manthan_rag_working.document_registry dr ON dr.id = cs.document_id
        WHERE dr.status = 'completed'
        {type_sql} {doc_sql}
        ORDER BY cs.embedding <=> %s::vector
        LIMIT %s
    """
    params = [emb] + type_params + doc_params + [emb, top_k]

    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    return [
        RetrievedChunk(
            chunk_id=r[0], document_id=r[1], text=r[2],
            page_number=r[3], clause_type=r[4], risk_level=r[5],
            distance=float(r[6]),
            document_filename=r[7], document_type=r[8],
            pdf_storage_path=r[9], pdf_bucket=r[10],
            store_type="clause",
        )
        for r in rows
    ]


def _query_document_store(conn, embedding: np.ndarray, document_types, document_id, top_k: int) -> list:
    type_sql, type_params = _type_filter(document_types)
    doc_sql, doc_params = _doc_filter(document_id, "ds")
    emb = _emb_str(embedding)

    sql = f"""
        SELECT
            ds.id::text, ds.document_id::text, ds.chunk_text,
            ds.page_number, ds.chunk_type, ds.section_title, ds.source_doi,
            (ds.embedding <=> %s::vector) AS distance,
            dr.original_filename, dr.document_type,
            dr.storage_path, dr.storage_bucket
        FROM manthan_rag_working.document_store ds
        JOIN manthan_rag_working.document_registry dr ON dr.id = ds.document_id
        WHERE dr.status = 'completed'
        {type_sql} {doc_sql}
        ORDER BY ds.embedding <=> %s::vector
        LIMIT %s
    """
    params = [emb] + type_params + doc_params + [emb, top_k]

    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    return [
        RetrievedChunk(
            chunk_id=r[0], document_id=r[1], text=r[2],
            page_number=r[3], chunk_type=r[4], section_title=r[5], source_doi=r[6],
            distance=float(r[7]),
            document_filename=r[8], document_type=r[9],
            pdf_storage_path=r[10], pdf_bucket=r[11],
            store_type="research",
        )
        for r in rows
    ]


def _query_table_store(conn, embedding: np.ndarray, document_types, document_id, top_k: int) -> list:
    """Query table content via child row-windows (table_chunk_store) when
    TABLE_CHILD_SEARCH_ENABLED, falling back to parent-summary ANN for tables
    that have no children (tiny/image-derived tables with empty json_data).

    Result deduplication: multiple windows from the same table_id are collapsed
    to the best-distance window so one wide table can't flood the pool.
    When TABLE_CHILD_SEARCH_ENABLED is False, the original parent-only ANN path
    is used unchanged.
    """
    from app.config import settings as _cfg

    if not _cfg.TABLE_CHILD_SEARCH_ENABLED:
        return _query_table_store_parent_only(conn, embedding, document_types, document_id, top_k)

    # ── Child ANN search (table_chunk_store JOIN table_store) ─────────────────
    type_sql_ts, type_params_ts = _type_filter(document_types, alias="dr")
    doc_sql_tcs, doc_params_tcs = _doc_filter(document_id, "tcs")
    emb = _emb_str(embedding)

    child_sql = f"""
        SELECT
            tcs.id::text,
            tcs.document_id::text,
            tcs.serialized_text,
            COALESCE(ts.page_number, tcs.page_number) AS page_number,
            ts.markdown_text,
            (tcs.embedding <=> %s::vector) AS distance,
            dr.original_filename,
            dr.document_type,
            dr.storage_path,
            dr.storage_bucket,
            ts.bbox,
            ts.id::text AS table_id
        FROM manthan_rag_working.table_chunk_store tcs
        JOIN manthan_rag_working.table_store ts
             ON ts.id = tcs.table_id
        JOIN manthan_rag_working.document_registry dr
             ON dr.id = tcs.document_id
        WHERE dr.status = 'completed'
          AND tcs.embedding IS NOT NULL
        {type_sql_ts} {doc_sql_tcs}
        ORDER BY tcs.embedding <=> %s::vector
        LIMIT %s
    """
    child_params = [emb] + type_params_ts + doc_params_tcs + [emb, top_k]

    with conn.cursor() as cur:
        cur.execute(child_sql, child_params)
        child_rows = cur.fetchall()

    # Build child results, then dedup by table_id keeping best (lowest) distance
    child_chunks: list[RetrievedChunk] = []
    seen_table_ids: dict[str, RetrievedChunk] = {}  # table_id → best chunk so far

    for r in child_rows:
        chunk = RetrievedChunk(
            chunk_id=r[0], document_id=r[1], text=r[2],
            page_number=r[3], table_markdown=r[4],
            distance=float(r[5]),
            document_filename=r[6], document_type=r[7],
            pdf_storage_path=r[8], pdf_bucket=r[9], bbox=r[10],
            store_type="table",
        )
        table_id = r[11]
        prior = seen_table_ids.get(table_id)
        if prior is None or chunk.distance < prior.distance:
            seen_table_ids[table_id] = chunk

    child_chunks = list(seen_table_ids.values())

    # ── Fallback parent ANN for tables with 0 children ────────────────────────
    # These are tables inserted via image-crop OCR or tiny tables that produced
    # no row windows (0 data rows).  We identify them by querying parent table_store
    # rows that do NOT appear in table_chunk_store for this document (or globally
    # for multi-doc queries).  The simplest efficient approach: run a separate
    # parent-only ANN limited to top_k, then exclude table_ids already seen above.
    parent_results = _query_table_store_parent_only(
        conn, embedding, document_types, document_id, top_k,
    )
    # Only keep parents whose table_id is NOT already covered by a child window
    for p in parent_results:
        if p.chunk_id not in seen_table_ids:
            child_chunks.append(p)

    child_chunks.sort(key=lambda c: c.distance)
    return child_chunks[:top_k]


def _query_table_store_parent_only(
    conn, embedding: np.ndarray, document_types, document_id, top_k: int
) -> list:
    """Original parent-summary ANN search on table_store.embedding.

    Used as:
    - The primary path when TABLE_CHILD_SEARCH_ENABLED=False.
    - The fallback branch inside _query_table_store() for tables with 0 children.
    """
    type_sql, type_params = _type_filter(document_types)
    doc_sql, doc_params = _doc_filter(document_id, "ts")
    emb = _emb_str(embedding)

    sql = f"""
        SELECT
            ts.id::text, ts.document_id::text,
            COALESCE(ts.table_summary, ts.raw_text, '') AS text,
            ts.page_number, ts.markdown_text,
            (ts.embedding <=> %s::vector) AS distance,
            dr.original_filename, dr.document_type,
            dr.storage_path, dr.storage_bucket, ts.bbox
        FROM manthan_rag_working.table_store ts
        JOIN manthan_rag_working.document_registry dr ON dr.id = ts.document_id
        WHERE dr.status = 'completed' AND ts.embedding IS NOT NULL
        {type_sql} {doc_sql}
        ORDER BY ts.embedding <=> %s::vector
        LIMIT %s
    """
    params = [emb] + type_params + doc_params + [emb, top_k]

    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()

    return [
        RetrievedChunk(
            chunk_id=r[0], document_id=r[1], text=r[2],
            page_number=r[3], table_markdown=r[4],
            distance=float(r[5]),
            document_filename=r[6], document_type=r[7],
            pdf_storage_path=r[8], pdf_bucket=r[9], bbox=r[10],
            store_type="table",
        )
        for r in rows
    ]


def _rows_to_image_chunks(rows: list) -> list:
    out = []
    for r in rows:
        structured = r[2] or ""
        ocr = r[3] or ""
        out.append(RetrievedChunk(
            chunk_id=r[0], document_id=r[1],
            text=(structured + ("\n" + ocr if ocr else "")).strip() or "(image)",
            caption=None, ocr_text=ocr or None,
            page_number=r[4], image_storage_path=r[5],
            distance=float(r[6]),
            document_filename=r[7], document_type=r[8],
            pdf_storage_path=r[9], pdf_bucket=r[10], bbox=r[11],
            store_type="image",
        ))
    return out


def graphrag_local_chunks(
    query: str,
    document_types: Optional[list] = None,
) -> list:
    """Feature 1.3 GraphRAG local search — entity-centric chunk retrieval.

    Calls graphrag_retriever.local_search to get {pg_id, document_id, store, score}
    records from Neo4j, then hydrates each pg_id to a RetrievedChunk by re-querying
    the appropriate Postgres store with WHERE id = ANY(%s).

    Returns [] when GRAPHRAG_ENABLED=False, graph unavailable, or on any error.
    """
    from app.config import settings as _cfg
    if not _cfg.GRAPHRAG_ENABLED:
        return []

    try:
        from app.services.graphrag_retriever import local_search
        graph_results = local_search(
            query=query,
            document_types=document_types,
            top_k_entities=_cfg.GRAPHRAG_LOCAL_TOP_ENTITIES,
            hops=_cfg.GRAPHRAG_LOCAL_HOPS,
        )
        if not graph_results:
            return []

        # Group pg_ids by store for batch hydration
        by_store: dict[str, list[dict]] = {}
        for r in graph_results:
            store = r.get("store", "vector_store")
            by_store.setdefault(store, []).append(r)

        # Map store name → hydration function
        _hydrators = {
            "vector_store": _hydrate_vector_store,
            "clause_store": _hydrate_clause_store,
            "document_store": _hydrate_document_store,
            "table_store": _hydrate_table_store,
        }

        chunks: list = []
        with get_db() as conn:
            for store_name, records in by_store.items():
                hydrate_fn = _hydrators.get(store_name)
                if hydrate_fn is None:
                    continue
                pg_ids = [r["pg_id"] for r in records if r.get("pg_id")]
                if not pg_ids:
                    continue
                score_map = {r["pg_id"]: r.get("score", 0.5) for r in records}
                try:
                    hydrated = hydrate_fn(conn, pg_ids)
                    for c in hydrated:
                        # Use graph score as distance proxy (inverted: high score = low distance)
                        c.distance = 1.0 - score_map.get(c.chunk_id, 0.5)
                    chunks.extend(hydrated)
                except Exception as exc:
                    logger.warning("graphrag hydration failed for %s: %s", store_name, exc)

        logger.info("graphrag_local_chunks: %d chunks from graph", len(chunks))
        return chunks

    except Exception as exc:
        logger.warning("graphrag_local_chunks failed (non-fatal): %s", exc)
        return []


def _hydrate_vector_store(conn, pg_ids: list[str]) -> list:
    """Hydrate vector_store rows by id. Returns RetrievedChunk list."""
    sql = """
        SELECT
            vs.id::text, vs.document_id::text, vs.chunk_text,
            vs.page_number, vs.section_title,
            0.0 AS distance,
            dr.original_filename, dr.document_type,
            dr.storage_path, dr.storage_bucket, vs.bbox
        FROM manthan_rag_working.vector_store vs
        JOIN manthan_rag_working.document_registry dr ON dr.id = vs.document_id
        WHERE vs.id = ANY(%s::uuid[])
    """
    with conn.cursor() as cur:
        cur.execute(sql, (pg_ids,))
        rows = cur.fetchall()
    return [
        RetrievedChunk(
            chunk_id=r[0], document_id=r[1], text=r[2],
            page_number=r[3], section_title=r[4],
            distance=float(r[5]),
            document_filename=r[6], document_type=r[7],
            pdf_storage_path=r[8], pdf_bucket=r[9], bbox=r[10],
            store_type="vector",
        )
        for r in rows
    ]


def _hydrate_clause_store(conn, pg_ids: list[str]) -> list:
    """Hydrate clause_store rows by id."""
    sql = """
        SELECT
            cs.id::text, cs.document_id::text, cs.clause_text,
            cs.page_number, cs.clause_type, cs.risk_level,
            0.0 AS distance,
            dr.original_filename, dr.document_type,
            dr.storage_path, dr.storage_bucket
        FROM manthan_rag_working.clause_store cs
        JOIN manthan_rag_working.document_registry dr ON dr.id = cs.document_id
        WHERE cs.id = ANY(%s::uuid[])
    """
    with conn.cursor() as cur:
        cur.execute(sql, (pg_ids,))
        rows = cur.fetchall()
    return [
        RetrievedChunk(
            chunk_id=r[0], document_id=r[1], text=r[2],
            page_number=r[3], clause_type=r[4], risk_level=r[5],
            distance=float(r[6]),
            document_filename=r[7], document_type=r[8],
            pdf_storage_path=r[9], pdf_bucket=r[10],
            store_type="clause",
        )
        for r in rows
    ]


def _hydrate_document_store(conn, pg_ids: list[str]) -> list:
    """Hydrate document_store rows by id."""
    sql = """
        SELECT
            ds.id::text, ds.document_id::text, ds.chunk_text,
            ds.page_number, ds.chunk_type, ds.section_title, ds.source_doi,
            0.0 AS distance,
            dr.original_filename, dr.document_type,
            dr.storage_path, dr.storage_bucket
        FROM manthan_rag_working.document_store ds
        JOIN manthan_rag_working.document_registry dr ON dr.id = ds.document_id
        WHERE ds.id = ANY(%s::uuid[])
    """
    with conn.cursor() as cur:
        cur.execute(sql, (pg_ids,))
        rows = cur.fetchall()
    return [
        RetrievedChunk(
            chunk_id=r[0], document_id=r[1], text=r[2],
            page_number=r[3], chunk_type=r[4], section_title=r[5], source_doi=r[6],
            distance=float(r[7]),
            document_filename=r[8], document_type=r[9],
            pdf_storage_path=r[10], pdf_bucket=r[11],
            store_type="research",
        )
        for r in rows
    ]


def _hydrate_table_store(conn, pg_ids: list[str]) -> list:
    """Hydrate table_store rows by id."""
    sql = """
        SELECT
            ts.id::text, ts.document_id::text,
            COALESCE(ts.table_summary, ts.raw_text, '') AS text,
            ts.page_number, ts.markdown_text,
            0.0 AS distance,
            dr.original_filename, dr.document_type,
            dr.storage_path, dr.storage_bucket, ts.bbox
        FROM manthan_rag_working.table_store ts
        JOIN manthan_rag_working.document_registry dr ON dr.id = ts.document_id
        WHERE ts.id = ANY(%s::uuid[])
    """
    with conn.cursor() as cur:
        cur.execute(sql, (pg_ids,))
        rows = cur.fetchall()
    return [
        RetrievedChunk(
            chunk_id=r[0], document_id=r[1], text=r[2],
            page_number=r[3], table_markdown=r[4],
            distance=float(r[5]),
            document_filename=r[6], document_type=r[7],
            pdf_storage_path=r[8], pdf_bucket=r[9], bbox=r[10],
            store_type="table",
        )
        for r in rows
    ]


def _query_image_store(conn, embedding: np.ndarray, document_types, document_id, top_k: int) -> list:
    type_sql, type_params = _type_filter(document_types)
    doc_sql, doc_params = _doc_filter(document_id, "img")
    emb = _emb_str(embedding)
    sql = f"""
        SELECT
            img.id::text, img.document_id::text, img.structured_content, img.ocr_text,
            img.page_number, img.storage_path,
            (img.embedding <=> %s::vector) AS distance,
            dr.original_filename, dr.document_type,
            dr.storage_path, dr.storage_bucket, img.bbox
        FROM manthan_rag_working.image_store img
        JOIN manthan_rag_working.document_registry dr ON dr.id = img.document_id
        WHERE dr.status = 'completed' AND img.embedding IS NOT NULL
        {type_sql} {doc_sql}
        ORDER BY img.embedding <=> %s::vector
        LIMIT %s
    """
    params = [emb] + type_params + doc_params + [emb, top_k]
    with conn.cursor() as cur:
        cur.execute(sql, params)
        rows = cur.fetchall()
    return _rows_to_image_chunks(rows)
