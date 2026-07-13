import asyncio
import json as _json
import time
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.services import retriever_service, reranker_service, synthesis_service
from app.services import hybrid_search_service


def _classic_retrieve_fn():
    """Retrieval entry point for the classic path. HYBRID_IN_CLASSIC_PATH=True
    swaps in hybrid semantic+keyword retrieval (same signature, same
    list[RetrievedChunk] shape) without the RAVEN/SPYDER agentic loop."""
    if settings.HYBRID_IN_CLASSIC_PATH:
        return hybrid_search_service.hybrid_retrieve
    return retriever_service.retrieve
from app.services.synthesis_service import retrieval_confidence as _retrieval_confidence
from app.services.synthesis_service import retrieval_confidence_breakdown as _retrieval_confidence_breakdown
from app.services.supabase_storage import create_signed_url

_blended_confidence_for_stream = synthesis_service.blended_confidence_for_stream

logger = logging.getLogger(__name__)
router = APIRouter()

_VALID_DOC_TYPES = {"policy", "financial", "legal", "entity", "research"}


class TableFilterRequest(BaseModel):
    """Optional structured prefilter for table_store search (Slice 4 — hybrid
    metadata-filtered table retrieval). All fields optional; omitting the whole
    object (or leaving every field None/False) is a no-op — identical
    retrieval behavior to before this model existed."""
    currency: Optional[str] = None
    fiscal_year: Optional[str] = None
    table_category: Optional[str] = None
    numeric_only: bool = False
    min_quality: Optional[str] = None


def _to_table_filters(req_filters: Optional[TableFilterRequest]) -> Optional[retriever_service.TableFilters]:
    """Convert the API-layer TableFilterRequest into the service-layer
    TableFilters dataclass. None in => None out (no-op, unchanged behavior)."""
    if req_filters is None:
        return None
    return retriever_service.TableFilters(
        currency=req_filters.currency,
        fiscal_year=req_filters.fiscal_year,
        table_category=req_filters.table_category,
        numeric_only=req_filters.numeric_only,
        min_quality=req_filters.min_quality,
    )


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    document_types: Optional[list] = None
    document_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranker: bool = True
    # Slice 4 (optional, additive): structured table_store prefilter. Only
    # consumed by the classic (non-agentic) path today — see
    # retriever_service.retrieve(table_filters=...). TODO: thread through
    # agentic_pipeline.run() if/when the agentic path needs explicit table
    # filters too; not required for this slice (no LLM intent inference).
    table_filters: Optional[TableFilterRequest] = None
    enable_hybrid: Optional[bool] = None
    enable_graphrag: Optional[bool] = None


class CitationItem(BaseModel):
    document_id: str
    filename: str
    chunk_text: str
    store_type: str
    relevance_score: float
    page_number: Optional[int] = None
    # Multi-page continuation tables (Phase 1 merge + hybrid-retrieval Phase 2
    # threading): the last page a table row-window spans, when different from
    # page_number (the start page). None for every non-table citation and for
    # ordinary single-page table windows — backward-compatible default.
    page_number_end: Optional[int] = None
    section_title: Optional[str] = None
    clause_type: Optional[str] = None
    risk_level: Optional[str] = None
    chunk_type: Optional[str] = None
    source_doi: Optional[str] = None
    table_markdown: Optional[str] = None
    image_url: Optional[str] = None
    caption: Optional[str] = None
    ocr_text: Optional[str] = None
    pdf_url: Optional[str] = None
    bbox: Optional[dict] = None


RERANK_PER_STORE_CAP = 8


def _rank_chunks(query: str, retrieved: list, top_k: int, use_reranker: bool):
    """Build a balanced per-store pool, then rank it. Cross-encoder reranks the
    whole pool (fair cross-store fusion); RRF is used when the reranker is off or
    errors. Returns (final_chunks, pool_size)."""
    pool = retriever_service.balanced_pool(retrieved, per_store_cap=RERANK_PER_STORE_CAP)
    if use_reranker:
        try:
            return reranker_service.rerank(query, pool, top_k=top_k), len(pool)
        except Exception as e:
            logger.warning("Reranker error, falling back to RRF: %s", e)
    return retriever_service.rrf_merge(pool)[:top_k], len(pool)


def _citation_from_chunk(c, bucket: str) -> "CitationItem":
    image_url = None
    if getattr(c, "image_storage_path", None):
        try:
            image_url = create_signed_url(bucket, c.image_storage_path)
        except Exception as exc:
            logger.warning("Signed URL mint failed for %s: %s", c.image_storage_path, exc)

    pdf_url = None
    pdf_path = getattr(c, "pdf_storage_path", None)
    if pdf_path:
        pdf_bucket = getattr(c, "pdf_bucket", None) or bucket
        try:
            pdf_url = create_signed_url(pdf_bucket, pdf_path)
            if c.page_number:
                pdf_url = f"{pdf_url}#page={c.page_number}"
        except Exception as exc:
            logger.warning("PDF signed URL mint failed for %s: %s", pdf_path, exc)

    return CitationItem(
        document_id=c.document_id,
        filename=c.document_filename,
        chunk_text=c.text,
        store_type=c.store_type,
        relevance_score=round(c.relevance_score, 4),
        page_number=c.page_number,
        page_number_end=getattr(c, "page_number_end", None),
        section_title=c.section_title,
        clause_type=c.clause_type,
        risk_level=c.risk_level,
        chunk_type=c.chunk_type,
        source_doi=c.source_doi,
        table_markdown=c.table_markdown,
        image_url=image_url,
        caption=getattr(c, "caption", None),
        ocr_text=getattr(c, "ocr_text", None),
        pdf_url=pdf_url,
        bbox=getattr(c, "bbox", None),
    )


class QueryResponse(BaseModel):
    answer: str
    confidence: float
    # Additive: breaks "confidence" down into its weighted components (retrieval
    # signal vs. Gemma's self-rating, or just retrieval when no Gemma rating
    # exists — see synthesis_service.retrieval_confidence_breakdown /
    # _blended_breakdown / blended_confidence_for_stream). None only if
    # synthesis raised before a breakdown could be built.
    confidence_breakdown: Optional[dict] = None
    citations: list[CitationItem]
    retrieval_stats: dict
    query: str
    processing_time_seconds: float
    notes: Optional[str] = None
    agentic_stats: Optional[dict] = None
    # Phase 2 (additive, optional): exact structured table query result
    # (SUM/AVG/COUNT/MIN/MAX or exact row/column lookup), populated only when
    # STRUCTURED_QUERY_ENABLED and the query was recognized as such by
    # table_query_engine.try_structured_query(). None/absent for every
    # ordinary semantic query — no behavior change otherwise.
    structured_result: Optional[dict] = None


def _try_structured_query(req: "QueryRequest") -> Optional[dict]:
    """Gate + call table_query_engine.try_structured_query(). Returns None
    (and never raises) when the feature is disabled or nothing is recognized,
    so callers can treat this as a pure additive best-effort step."""
    if not settings.STRUCTURED_QUERY_ENABLED:
        return None
    try:
        from app.services.table_query_engine import try_structured_query
        return try_structured_query(
            req.query,
            document_id=req.document_id,
            document_types=req.document_types,
        )
    except Exception as exc:
        logger.warning("Structured query engine failed (non-fatal): %s", exc)
        return None


def _format_structured_fact(structured: dict) -> str:
    """Render the structured result as an authoritative computed-fact prefix
    for the synthesis prompt, so Gemma can cite it directly instead of
    estimating from retrieved text."""
    op = structured.get("operation")
    column = structured.get("column")
    value = structured.get("value")
    filter_desc = structured.get("filter_description") or ""
    row_count = structured.get("row_count_considered")

    if op == "LOOKUP":
        summary = f"{column} = {value} ({filter_desc})"
    else:
        summary = f"{op}({column}) = {value} across {row_count} rows ({filter_desc})"

    return f"Exact computed result (structured query): {summary}"


_CONVERSATIONAL_PATTERNS = {
    "hi", "hello", "hey", "hiya", "howdy",
    "thanks", "thank you", "thank you!", "thanks!", "ty",
    "ok", "okay", "ok!", "okay!", "cool", "got it", "alright",
    "bye", "goodbye", "see you", "good morning", "good afternoon", "good evening",
    "how are you", "how are you?", "what can you do", "what can you do?",
    "who are you", "who are you?", "help", "help me",
}


def _is_conversational(query: str) -> bool:
    """Return True if the query is a greeting, small talk, or otherwise unrelated
    to document retrieval. Checked before any retrieval to avoid injecting document
    context into conversational responses."""
    q = query.strip().lower().rstrip("!?.,")
    if q in _CONVERSATIONAL_PATTERNS:
        return True
    # Very short queries (<= 3 words) with no domain-specific words
    words = q.split()
    if len(words) <= 2 and not any(c.isdigit() for c in q):
        # Allow through if it contains typical question starters that suggest doc intent
        doc_starters = {"what", "which", "when", "where", "who", "how", "why", "list", "show", "find", "summarize", "explain"}
        if not any(w in doc_starters for w in words):
            return True
    return False


@router.post("/query", response_model=QueryResponse)
async def query_documents(req: QueryRequest):
    """Async handler — blocking DB/rerank work runs in a thread pool so the
    event loop stays free to accept new connections from other users. The Gemma
    call uses an AsyncClient + semaphore so concurrent requests queue gracefully
    instead of exhausting threads or flooding the CDAC endpoint.

    When AGENTIC_RAG_ENABLED=True the retrieve→graph_expand→_rank_chunks block
    is replaced by agentic_pipeline.run() which runs RAVEN + bounded hybrid loop
    + SPYDER. The synthesis and response shape are unchanged."""
    start = time.time()

    # Short-circuit: conversational / off-topic queries must not trigger retrieval.
    if _is_conversational(req.query):
        conv_answer = await synthesis_service.synthesize_conversational(req.query)
        return QueryResponse(
            answer=conv_answer,
            confidence=1.0,
            citations=[],
            retrieval_stats={"total_retrieved": 0, "after_reranking": 0, "stores_searched": []},
            query=req.query,
            processing_time_seconds=round(time.time() - start, 3),
        )

    if req.document_types:
        invalid = set(req.document_types) - _VALID_DOC_TYPES
        if invalid:
            raise HTTPException(status_code=400, detail=f"Invalid document_types: {sorted(invalid)}")

    agentic_stats: Optional[dict] = None

    if settings.AGENTIC_RAG_ENABLED:
        # ── Agentic path: RAVEN → hybrid loop → SPYDER ───────────────────────
        from app.services.agents import agentic_pipeline
        try:
            _t = time.time()
            final_chunks, agentic_stats = await agentic_pipeline.run(
                query=req.query,
                document_types=req.document_types,
                document_id=req.document_id,
                top_k=req.top_k,
                use_reranker=req.use_reranker,
                table_filters=_to_table_filters(req.table_filters),
                enable_hybrid=req.enable_hybrid,
                enable_graphrag=req.enable_graphrag,
            )
            logger.info(
                "STAGE agentic: %.2fs (loops=%d chunks=%d)",
                time.time() - _t,
                agentic_stats.get("loops", 0),
                len(final_chunks),
            )
        except Exception as e:
            logger.exception("Agentic pipeline failed")
            raise HTTPException(status_code=500, detail=f"Agentic pipeline failed: {e}")

        # agentic_pipeline.run() short-circuits to ([], {"graph_mode": "global",
        # "global_answer": {...}}) when route_graphrag picked global community
        # search — mirror the classic path's early-return here, otherwise this
        # falls through to "No relevant documents found" below and the real
        # graph-synthesized answer is silently discarded.
        if agentic_stats.get("graph_mode") == "global":
            _global_answer = agentic_stats.get("global_answer") or {}
            if _global_answer.get("answer"):
                return QueryResponse(
                    answer=_global_answer["answer"],
                    confidence=0.6,
                    citations=[],
                    retrieval_stats={
                        "total_retrieved": 0,
                        "pool_size": 0,
                        "after_reranking": 0,
                        "stores_searched": ["graph_communities"],
                        "graph_mode": "global",
                        "used_communities": _global_answer.get("used_communities", []),
                    },
                    query=req.query,
                    processing_time_seconds=round(time.time() - start, 2),
                    notes="Answer synthesized from knowledge graph community summaries.",
                    agentic_stats=agentic_stats,
                )

        if not final_chunks:
            return QueryResponse(
                answer=(
                    "No relevant documents found. "
                    "Please upload relevant documents or try a broader query."
                ),
                confidence=0.0,
                citations=[],
                retrieval_stats={"total_retrieved": 0, "after_reranking": 0, "stores_searched": []},
                query=req.query,
                processing_time_seconds=round(time.time() - start, 2),
                agentic_stats=agentic_stats,
            )

        stores_searched = list({c.store_type for c in final_chunks})
        pool_size = len(final_chunks)
        total_retrieved = len(final_chunks)

    else:
        # ── Classic path (unchanged) ──────────────────────────────────────────
        # Retrieval: blocking psycopg2 + BGE embedding — run in thread pool
        try:
            _t = time.time()
            retrieved = await asyncio.to_thread(
                _classic_retrieve_fn(),
                query=req.query,
                document_types=req.document_types,
                document_id=req.document_id,
                top_k_per_store=10,
                table_filters=_to_table_filters(req.table_filters),
            )
            logger.info("STAGE retrieve: %.2fs (%d chunks)", time.time() - _t, len(retrieved))
        except OSError as e:
            # Windows error 1455 = page file too small to create a new thread.
            # Threads should have been pre-created at startup so this should not
            # happen, but guard against it so the user gets a retriable 503.
            if getattr(e, "winerror", None) == 1455 or "paging file" in str(e).lower():
                logger.error("Windows page-file exhaustion during retrieval: %s", e)
                raise HTTPException(
                    status_code=503,
                    detail="Server is under memory pressure — please retry in a moment.",
                )
            logger.exception("Retrieval failed (OSError)")
            raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")
        except Exception as e:
            logger.exception("Retrieval failed")
            raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")

        # ── GraphRAG local/global routing (Feature 1.3) ──────────────────────
        # Gate: GRAPHRAG_ENABLED AND graph available AND not pinned to one doc.
        graph_mode = "none"
        global_answer: Optional[dict] = None
        graph_expanded = 0

        if settings.GRAPHRAG_ENABLED and not req.document_id:
            try:
                from app.services import graph_service as _gs
                if _gs.is_available():
                    from app.services.graphrag_retriever import route_graphrag
                    graph_mode = await asyncio.to_thread(route_graphrag, req.query)
                    logger.info("STAGE graphrag-route: mode=%s", graph_mode)
            except Exception as _gr_exc:
                logger.warning("GraphRAG routing failed (non-fatal): %s", _gr_exc)
                graph_mode = "none"

        if graph_mode == "global":
            # Global map-reduce: answer comes from community summaries
            try:
                _t = time.time()
                from app.services.graphrag_retriever import global_search
                global_answer = await global_search(req.query, max_communities=settings.GRAPHRAG_GLOBAL_MAX_COMMUNITIES)
                logger.info("STAGE graphrag-global: %.2fs answer_len=%d",
                            time.time() - _t, len(global_answer.get("answer", "")))
            except Exception as _gs_exc:
                logger.warning("GraphRAG global_search failed (non-fatal): %s", _gs_exc)
                global_answer = None

            if global_answer and global_answer.get("answer"):
                # Return global answer in same QueryResponse shape
                retrieval_stats_global: dict = {
                    "total_retrieved": 0,
                    "pool_size": 0,
                    "after_reranking": 0,
                    "stores_searched": ["graph_communities"],
                    "graph_mode": "global",
                    "used_communities": global_answer.get("used_communities", []),
                }
                return QueryResponse(
                    answer=global_answer["answer"],
                    confidence=0.6,
                    citations=[],
                    retrieval_stats=retrieval_stats_global,
                    query=req.query,
                    processing_time_seconds=round(time.time() - start, 2),
                    notes="Answer synthesized from knowledge graph community summaries.",
                )

        elif graph_mode == "local":
            # Local entity-centric: merge graph chunks into the rerank pool
            try:
                _t = time.time()
                graph_chunks = await asyncio.to_thread(
                    retriever_service.graphrag_local_chunks,
                    req.query, req.document_types,
                )
                if graph_chunks:
                    # Dedup by chunk_id
                    existing_ids = {c.chunk_id for c in retrieved}
                    new_chunks = [c for c in graph_chunks if c.chunk_id not in existing_ids]
                    retrieved.extend(new_chunks)
                    graph_expanded = len(new_chunks)
                    logger.info("STAGE graphrag-local: %.2fs (+%d graph chunks)",
                                time.time() - _t, graph_expanded)
            except Exception as _gl_exc:
                logger.warning("GraphRAG local_search failed (non-fatal): %s", _gl_exc)

        # Multi-PDF graph expansion (best-effort, no-op when Neo4j down). Skip when
        # the caller pinned a single document — expanding to other docs is wrong then.
        # Also skip if graph_mode handled expansion above.
        if graph_mode == "none" and retrieved and not req.document_id:
            try:
                _t = time.time()
                extra = await asyncio.to_thread(
                    retriever_service.graph_expanded_chunks,
                    req.query, retrieved,
                    document_types=req.document_types,
                )
                if extra:
                    retrieved.extend(extra)
                    graph_expanded = len(extra)
                    logger.info("STAGE graph-expand: %.2fs (+%d chunks)", time.time() - _t, graph_expanded)
            except Exception as e:
                logger.warning("Graph expansion skipped: %s", e)

        total_retrieved = len(retrieved)

        if not retrieved:
            return QueryResponse(
                answer=(
                    "No relevant documents found. "
                    "Please upload relevant documents or try a broader query."
                ),
                confidence=0.0,
                citations=[],
                retrieval_stats={"total_retrieved": 0, "after_reranking": 0, "stores_searched": []},
                query=req.query,
                processing_time_seconds=round(time.time() - start, 2),
            )

        # Balanced per-store pool → cross-encoder rerank (CPU-heavy) — thread pool
        _t = time.time()
        final_chunks, pool_size = await asyncio.to_thread(
            _rank_chunks, req.query, retrieved, req.top_k, req.use_reranker
        )
        logger.info("STAGE rank: %.2fs (pool=%d)", time.time() - _t, pool_size)

        stores_searched = list({c.store_type for c in retrieved})

    # ── Structured table query (Phase 2, additive) ───────────────────────────
    # Runs alongside retrieval/rerank above — never replaces it. When it
    # recognizes an exact aggregate/lookup intent, its computed fact is
    # prefixed onto the synthesis query so Gemma can cite the exact number
    # instead of estimating from retrieved text. When it returns None
    # (feature disabled or intent not recognized), synthesis_query stays
    # byte-identical to req.query — no behavior change.
    structured_result = await asyncio.to_thread(_try_structured_query, req)
    synthesis_query = req.query
    if structured_result is not None:
        synthesis_query = f"{_format_structured_fact(structured_result)}\n\n{req.query}"

    # ── Synthesis — same for both paths ──────────────────────────────────────
    try:
        _t = time.time()
        synthesis = await synthesis_service.synthesize(synthesis_query, final_chunks)
        logger.info("STAGE synthesize: %.2fs", time.time() - _t)
    except Exception as e:
        logger.exception("Synthesis failed")
        synthesis = {
            "answer": "Answer synthesis failed. Please review the citations below.",
            "confidence": 0.0,
            "confidence_breakdown": None,
            "sources_used": [],
            "notes": str(e),
        }

    bucket = settings.SUPABASE_STORAGE_BUCKET
    citations = [_citation_from_chunk(c, bucket) for c in final_chunks]

    retrieval_stats: dict = {
        "total_retrieved": total_retrieved,
        "pool_size": pool_size,
        "after_reranking": len(final_chunks),
        "stores_searched": stores_searched,
    }
    if settings.AGENTIC_RAG_ENABLED:
        # graph_mode/graph_expanded were computed inside agentic_pipeline.run()
        # (Phase 0 route_graphrag + local-search merge) and returned via
        # agentic_stats — they never existed as query.py locals on this path,
        # so pull them from there instead of the classic-path variables below.
        retrieval_stats["graph_mode"] = (agentic_stats or {}).get("graph_mode", "none")
        retrieval_stats["graph_expanded"] = (agentic_stats or {}).get("graph_expanded", 0)
    else:
        retrieval_stats["graph_expanded"] = graph_expanded  # type: ignore[name-defined]
        retrieval_stats["graph_mode"] = graph_mode  # type: ignore[name-defined]

    return QueryResponse(
        answer=synthesis["answer"],
        confidence=synthesis["confidence"],
        confidence_breakdown=synthesis.get("confidence_breakdown"),
        citations=citations,
        retrieval_stats=retrieval_stats,
        query=req.query,
        processing_time_seconds=round(time.time() - start, 2),
        notes=synthesis.get("notes"),
        agentic_stats=agentic_stats,
        structured_result=structured_result,
    )


_SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


@router.post("/query/stream")
async def query_documents_stream(req: QueryRequest):
    """SSE streaming variant — emits token deltas then a final metadata event.
    The frontend uses this for real-time display; /query returns a full JSON object.

    IMPORTANT: ALL blocking work (retrieval, graph expansion, reranking) is now
    performed INSIDE the async generator body, after an initial heartbeat event is
    yielded.  This causes FastAPI to flush HTTP 200 headers to the client on the
    very first yield, establishing the SSE connection before any slow work begins.
    Without this, headers were only sent after all pre-stream work completed (~30 s),
    causing the Next.js proxy's AbortController to fire before the backend responded.

    When AGENTIC_RAG_ENABLED=True:
    - Before token streaming, stage events are emitted:
      {"type":"stage","stage":"raven"|"hybrid"|"spyder","loop":n,"detail":{...}}
    - The done event gains an "agentic_stats" key.
    - The existing token/done contract is unchanged so old frontend keeps working.
    """
    start = time.time()

    # Short-circuit: conversational / off-topic queries must not trigger retrieval.
    if _is_conversational(req.query):
        conv_answer = await synthesis_service.synthesize_conversational(req.query)
        async def _conv_stream():
            yield f"data: {_json.dumps({'type': 'token', 'text': conv_answer})}\n\n"
            yield f"data: {_json.dumps({'type': 'done', 'answer': conv_answer, 'confidence': 1.0, 'citations': [], 'retrieval_stats': {'total_retrieved': 0, 'after_reranking': 0, 'stores_searched': []}, 'query': req.query, 'processing_time_seconds': round(time.time() - start, 3)})}\n\n"
        return StreamingResponse(_conv_stream(), media_type="text/event-stream", headers=_SSE_HEADERS)

    if req.document_types:
        invalid = set(req.document_types) - _VALID_DOC_TYPES
        if invalid:
            raise HTTPException(status_code=400, detail=f"Invalid document_types: {sorted(invalid)}")

    if settings.AGENTIC_RAG_ENABLED:
        # ── Agentic path ──────────────────────────────────────────────────────
        from app.services.agents import agentic_pipeline

        async def _stream_agentic_full():
            # Emit heartbeat immediately so HTTP headers are flushed to the
            # client before the pipeline blocks on retrieval.
            yield f"data: {_json.dumps({'type': 'status', 'stage': 'retrieving', 'message': 'Searching documents...'})}\n\n"

            # Stage events queue: on_stage callback deposits events here;
            # the SSE generator drains them before streaming tokens.
            stage_events: list = []

            async def on_stage(stage_name: str, detail: dict) -> None:
                loop_n = detail.get("loop", 0)
                ev = {"type": "stage", "stage": stage_name, "loop": loop_n, "detail": detail}
                stage_events.append(ev)

            try:
                final_chunks, agentic_stats = await agentic_pipeline.run(
                    query=req.query,
                    document_types=req.document_types,
                    document_id=req.document_id,
                    top_k=req.top_k,
                    use_reranker=req.use_reranker,
                    on_stage=on_stage,
                    table_filters=_to_table_filters(req.table_filters),
                    enable_hybrid=req.enable_hybrid,
                    enable_graphrag=req.enable_graphrag,
                )
            except Exception as e:
                logger.exception("Agentic pipeline failed (stream)")
                yield f"data: {_json.dumps({'type': 'error', 'message': f'Agentic pipeline failed: {e}'})}\n\n"
                yield "data: [DONE]\n\n"
                return

            # Flush any queued stage events
            for ev in stage_events:
                yield f"data: {_json.dumps(ev)}\n\n"

            # Mirror the non-streaming agentic branch: a global-mode answer
            # comes back as ([], {"graph_mode": "global", "global_answer": {...}})
            # and must be streamed as the real answer, not dropped into the
            # "no documents found" branch below.
            if agentic_stats.get("graph_mode") == "global":
                _global_answer = agentic_stats.get("global_answer") or {}
                if _global_answer.get("answer"):
                    yield f"data: {_json.dumps({'type': 'token', 'text': _global_answer['answer']})}\n\n"
                    yield f"data: {_json.dumps({'type': 'done', 'citations': [], 'confidence': 0.6, 'retrieval_stats': {'total_retrieved': 0, 'pool_size': 0, 'after_reranking': 0, 'stores_searched': ['graph_communities'], 'graph_mode': 'global', 'used_communities': _global_answer.get('used_communities', [])}, 'query': req.query, 'processing_time_seconds': round(time.time() - start, 2), 'notes': 'Answer synthesized from knowledge graph community summaries.', 'agentic_stats': agentic_stats})}\n\n"
                    yield "data: [DONE]\n\n"
                    return

            if not final_chunks:
                yield f"data: {_json.dumps({'type': 'token', 'text': 'No relevant documents found. Please upload relevant documents or try a broader query.'})}\n\n"
                yield f"data: {_json.dumps({'type': 'done', 'citations': [], 'confidence': 0.0, 'retrieval_stats': {'total_retrieved': 0, 'after_reranking': 0, 'stores_searched': []}, 'query': req.query, 'processing_time_seconds': round(time.time() - start, 2), 'agentic_stats': agentic_stats})}\n\n"
                yield "data: [DONE]\n\n"
                return

            stores_searched = list({c.store_type for c in final_chunks})
            pool_size = len(final_chunks)
            total_retrieved = len(final_chunks)
            bucket = settings.SUPABASE_STORAGE_BUCKET
            citations = [_citation_from_chunk(c, bucket) for c in final_chunks]

            synthesis_ok = True
            try:
                async for token in synthesis_service.synthesize_stream(req.query, final_chunks):
                    yield f"data: {_json.dumps({'type': 'token', 'text': token})}\n\n"
            except Exception:
                logger.exception("Streaming synthesis error (agentic)")
                synthesis_ok = False
                yield f"data: {_json.dumps({'type': 'token', 'text': 'Answer synthesis failed. Please review the citations below.'})}\n\n"

            confidence = (
                min(round(sum(c.relevance_score for c in final_chunks) / len(final_chunks), 2), 1.0)
                if final_chunks else 0.0
            )
            confidence_breakdown = {
                "method": "chunk_average",
                "final": confidence,
                "components": [
                    {
                        "label": f"Average relevance across {len(final_chunks)} chunk(s)",
                        "score": confidence,
                        "weight": 1.0,
                        "detail": None,
                    },
                ],
            }
            done_payload = {
                "type": "done",
                "citations": [c.model_dump() for c in citations],
                "confidence": confidence,
                "confidence_breakdown": confidence_breakdown,
                "retrieval_stats": {
                    "total_retrieved": total_retrieved,
                    "pool_size": pool_size,
                    "after_reranking": len(final_chunks),
                    "stores_searched": stores_searched,
                    "graph_mode": agentic_stats.get("graph_mode", "none"),
                    "graph_expanded": agentic_stats.get("graph_expanded", 0),
                },
                "query": req.query,
                "processing_time_seconds": round(time.time() - start, 2),
                "notes": None if synthesis_ok else "Synthesis error — citations shown below.",
                "agentic_stats": agentic_stats,
            }
            yield f"data: {_json.dumps(done_payload)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream_agentic_full(), media_type="text/event-stream", headers=_SSE_HEADERS)

    else:
        # ── Classic path ──────────────────────────────────────────────────────
        # ALL blocking work (retrieve, graph-expand, rerank, structured query)
        # is performed INSIDE the generator, after the initial heartbeat yield.
        # This lets FastAPI flush HTTP 200 + SSE headers to the client immediately,
        # preventing the Next.js proxy's 180 s AbortController from firing while
        # the backend is still in the pipeline.

        async def _stream():
            # ── 1. Heartbeat — establish the SSE connection before any blocking work ──
            yield f"data: {_json.dumps({'type': 'status', 'stage': 'retrieving', 'message': 'Searching documents...'})}\n\n"

            # ── 2. Retrieval ──────────────────────────────────────────────────
            try:
                _t = time.time()
                retrieved = await asyncio.to_thread(
                    _classic_retrieve_fn(),
                    query=req.query,
                    document_types=req.document_types,
                    document_id=req.document_id,
                    top_k_per_store=10,
                    table_filters=_to_table_filters(req.table_filters),
                )
                logger.info("STAGE retrieve (stream): %.2fs (%d chunks)", time.time() - _t, len(retrieved))
            except Exception as e:
                logger.exception("Retrieval failed (stream)")
                yield f"data: {_json.dumps({'type': 'error', 'message': f'Retrieval failed: {e}'})}\n\n"
                yield "data: [DONE]\n\n"
                return

            if not retrieved:
                yield f"data: {_json.dumps({'type': 'token', 'text': 'No relevant documents found. Please upload relevant documents or try a broader query.'})}\n\n"
                yield f"data: {_json.dumps({'type': 'done', 'citations': [], 'confidence': 0.0, 'retrieval_stats': {'total_retrieved': 0, 'after_reranking': 0, 'stores_searched': []}, 'query': req.query, 'processing_time_seconds': round(time.time() - start, 2)})}\n\n"
                yield "data: [DONE]\n\n"
                return

            # ── 3. GraphRAG routing ───────────────────────────────────────────
            stream_graph_mode = "none"
            stream_graph_expanded = 0

            if settings.GRAPHRAG_ENABLED and not req.document_id:
                try:
                    from app.services import graph_service as _gs_stream
                    if _gs_stream.is_available():
                        from app.services.graphrag_retriever import route_graphrag as _rg
                        stream_graph_mode = await asyncio.to_thread(_rg, req.query)
                except Exception as _sgr_exc:
                    logger.warning("GraphRAG routing (stream) failed: %s", _sgr_exc)

            if stream_graph_mode == "global":
                try:
                    from app.services.graphrag_retriever import global_search as _global_s
                    try:
                        _ga = await _global_s(req.query, max_communities=settings.GRAPHRAG_GLOBAL_MAX_COMMUNITIES)
                        answer_text = _ga.get("answer", "") if _ga else ""
                        if not answer_text:
                            answer_text = "No relevant information found in knowledge graph communities."
                        yield f"data: {_json.dumps({'type': 'token', 'text': answer_text})}\n\n"
                        done_payload_g = {
                            "type": "done",
                            "citations": [],
                            "confidence": 0.6,
                            "retrieval_stats": {
                                "total_retrieved": 0,
                                "pool_size": 0,
                                "after_reranking": 0,
                                "stores_searched": ["graph_communities"],
                                "graph_mode": "global",
                                "used_communities": (_ga or {}).get("used_communities", []),
                            },
                            "query": req.query,
                            "processing_time_seconds": round(time.time() - start, 2),
                            "notes": "Answer synthesized from knowledge graph community summaries.",
                        }
                        yield f"data: {_json.dumps(done_payload_g)}\n\n"
                        yield "data: [DONE]\n\n"
                    except Exception as _gse:
                        logger.warning("GraphRAG global stream failed: %s", _gse)
                        yield f"data: {_json.dumps({'type': 'token', 'text': 'Global graph search failed — please try again.'})}\n\n"
                        yield f"data: {_json.dumps({'type': 'done', 'citations': [], 'confidence': 0.0, 'retrieval_stats': {}, 'query': req.query, 'processing_time_seconds': round(time.time() - start, 2)})}\n\n"
                        yield "data: [DONE]\n\n"
                    return
                except Exception as _g_imp_exc:
                    logger.warning("GraphRAG global stream import failed: %s", _g_imp_exc)

            elif stream_graph_mode == "local":
                try:
                    graph_chunks_s = await asyncio.to_thread(
                        retriever_service.graphrag_local_chunks,
                        req.query, req.document_types,
                    )
                    if graph_chunks_s:
                        existing_ids_s = {c.chunk_id for c in retrieved}
                        new_s = [c for c in graph_chunks_s if c.chunk_id not in existing_ids_s]
                        retrieved.extend(new_s)
                        stream_graph_expanded = len(new_s)
                except Exception as _sl_exc:
                    logger.warning("GraphRAG local (stream) failed: %s", _sl_exc)

            if stream_graph_mode == "none" and not req.document_id:
                try:
                    extra = await asyncio.to_thread(
                        retriever_service.graph_expanded_chunks,
                        req.query, retrieved,
                        document_types=req.document_types,
                    )
                    if extra:
                        retrieved.extend(extra)
                        stream_graph_expanded = len(extra)
                except Exception as e:
                    logger.warning("Graph expansion skipped: %s", e)

            # ── 4. Rerank ─────────────────────────────────────────────────────
            yield f"data: {_json.dumps({'type': 'status', 'stage': 'ranking', 'message': 'Ranking results...'})}\n\n"
            final_chunks, pool_size = await asyncio.to_thread(
                _rank_chunks, req.query, retrieved, req.top_k, req.use_reranker
            )
            stores_searched = list({c.store_type for c in retrieved})
            bucket = settings.SUPABASE_STORAGE_BUCKET
            citations = [_citation_from_chunk(c, bucket) for c in final_chunks]

            # ── 5. Structured table query (additive) ─────────────────────────
            structured_result = await asyncio.to_thread(_try_structured_query, req)
            synthesis_query = req.query
            if structured_result is not None:
                synthesis_query = f"{_format_structured_fact(structured_result)}\n\n{req.query}"

            # ── 6. Announce synthesis start ───────────────────────────────────
            yield f"data: {_json.dumps({'type': 'synthesis_start', 'model': settings.GEMMA4_MODEL_NAME, 'max_tokens': settings.GEMMA4_MAX_TOKENS, 'chunks_used': len(final_chunks), 'stores_searched': stores_searched, 'graph_mode': stream_graph_mode, 'graph_expanded': stream_graph_expanded})}\n\n"

            # ── 7. Stream synthesis tokens ────────────────────────────────────
            synthesis_ok = True
            answer_parts: list[str] = []
            try:
                async for token in synthesis_service.synthesize_stream(synthesis_query, final_chunks):
                    answer_parts.append(token)
                    yield f"data: {_json.dumps({'type': 'token', 'text': token})}\n\n"
            except Exception:
                logger.exception("Streaming synthesis error")
                synthesis_ok = False
                yield f"data: {_json.dumps({'type': 'token', 'text': 'Answer synthesis failed. Please review the citations below.'})}\n\n"

            # ── 8. Confidence (post-hoc LLM rating) ──────────────────────────
            if synthesis_ok and answer_parts:
                conf_result = await _blended_confidence_for_stream(
                    synthesis_query, "".join(answer_parts), final_chunks,
                )
            else:
                ret_breakdown = _retrieval_confidence_breakdown(final_chunks)
                conf_result = {
                    "confidence": ret_breakdown["score"],
                    "confidence_breakdown": {
                        "method": "retrieval_only",
                        "final": ret_breakdown["score"],
                        "components": [
                            {"label": "Retrieval confidence", "score": ret_breakdown["score"], "weight": 1.0, "detail": ret_breakdown},
                        ],
                    },
                }

            # ── 9. Done event ─────────────────────────────────────────────────
            done_payload = {
                "type": "done",
                "citations": [c.model_dump() for c in citations],
                "confidence": conf_result["confidence"],
                "confidence_breakdown": conf_result["confidence_breakdown"],
                "retrieval_stats": {
                    "total_retrieved": len(retrieved),
                    "pool_size": pool_size,
                    "after_reranking": len(final_chunks),
                    "stores_searched": stores_searched,
                    "graph_mode": stream_graph_mode,
                    "graph_expanded": stream_graph_expanded,
                },
                "query": req.query,
                "processing_time_seconds": round(time.time() - start, 2),
                "notes": None if synthesis_ok else "Synthesis error — citations shown below.",
                "structured_result": structured_result,
            }
            yield f"data: {_json.dumps(done_payload)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(_stream(), media_type="text/event-stream", headers=_SSE_HEADERS)
