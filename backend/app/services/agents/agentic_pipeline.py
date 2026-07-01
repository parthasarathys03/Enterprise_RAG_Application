"""
Agentic Pipeline — bounded RAVEN + Hybrid + SPYDER loop (Feature 1.1).

Entry point:
    run(query, document_types, document_id, top_k, use_reranker, on_stage)
        -> tuple[list[RetrievedChunk], dict]

Loop control (per plan spec):
    1. RAVEN reframes the query (if RAVEN_ENABLED).
    2. Loop {
           a. hybrid_retrieve on working_query + fan-out over sub_queries, dedup by chunk_id.
           b. graph_expanded_chunks (best-effort, wrapped in try/except).
           c. _rank_chunks → cross-encoder or RRF.
           d. If SPYDER disabled OR loops >= AGENTIC_MAX_LOOPS → break.
           e. SPYDER judges sufficiency:
              - sufficient=True → break
              - confidence >= SPYDER_MIN_CONFIDENCE → break
              - reframed_query is None → break
              - otherwise: working_query = reframed_query, loop.
       }
    3. Returns (final_chunks, agentic_stats).

on_stage(stage_name, detail_dict) is an optional async callback fired before
each phase so the SSE layer can emit progress events to the frontend.

agentic_stats shape:
    {
        "raven": {"reframed": str, "sub_queries": [...], "store_hint": ..., "used_fallback": bool},
        "loops": int,
        "hybrid": bool,
    }
"""
import asyncio
import logging
from typing import Optional, Callable, Awaitable

from app.config import settings
from app.services.agents import raven_agent, spyder_agent
from app.services import hybrid_search_service, retriever_service
from app.api.routes.query import _rank_chunks  # reuse exactly

logger = logging.getLogger(__name__)


async def run(
    query: str,
    document_types: Optional[list] = None,
    document_id: Optional[str] = None,
    top_k: int = 5,
    use_reranker: bool = True,
    on_stage: Optional[Callable[[str, dict], Awaitable[None]]] = None,
) -> tuple:
    """Run the agentic retrieve → judge → refine loop.

    Returns (final_chunks: list[RetrievedChunk], agentic_stats: dict).
    """

    async def _emit(stage: str, detail: dict = None) -> None:
        if on_stage is not None:
            try:
                await on_stage(stage, detail or {})
            except Exception as exc:
                logger.warning("on_stage callback error (%s): %s", stage, exc)

    # ── Phase 1: RAVEN reframing ──────────────────────────────────────────────
    await _emit("raven", {"query": query})

    raven_result = await raven_agent.reframe(query)
    working_query = raven_result["reframed"] or query
    sub_queries: list = raven_result.get("sub_queries") or []
    store_hint: Optional[dict] = raven_result.get("store_hint")

    logger.info(
        "RAVEN: reframed=%r sub_queries=%d used_fallback=%s",
        working_query[:80], len(sub_queries), raven_result.get("used_fallback"),
    )

    agentic_stats = {
        "raven": raven_result,
        "loops": 0,
        "hybrid": settings.HYBRID_SEARCH_ENABLED,
    }

    final_chunks: list = []
    loops = 0
    max_loops = settings.AGENTIC_MAX_LOOPS

    # ── Bounded retrieval loop ────────────────────────────────────────────────
    while True:
        loops += 1
        await _emit("hybrid", {"loop": loops, "query": working_query})

        # Build the set of all queries to fan out: primary + sub_queries
        all_queries = [working_query]
        if sub_queries:
            all_queries += sub_queries

        # Fan out hybrid retrieve for each query (sync, offloaded to thread pool)
        seen_ids: set = set()
        merged: list = []

        for q in all_queries:
            try:
                chunks = await asyncio.to_thread(
                    hybrid_search_service.hybrid_retrieve,
                    q,
                    document_types,
                    document_id,
                    15,  # top_k_per_store
                    store_hint,
                )
                for c in chunks:
                    if c.chunk_id not in seen_ids:
                        seen_ids.add(c.chunk_id)
                        merged.append(c)
            except Exception as exc:
                logger.warning("hybrid_retrieve failed for query %r: %s", q[:60], exc)

        # Graph expansion (best-effort)
        if merged and not document_id:
            try:
                extra = await asyncio.to_thread(
                    retriever_service.graph_expanded_chunks,
                    working_query, merged,
                    document_types=document_types,
                )
                for c in extra:
                    if c.chunk_id not in seen_ids:
                        seen_ids.add(c.chunk_id)
                        merged.append(c)
            except Exception as exc:
                logger.warning("Graph expansion failed (non-fatal): %s", exc)

        # Cross-encoder rerank (or RRF fallback) — sync, offloaded
        if merged:
            try:
                final_chunks, _pool_size = await asyncio.to_thread(
                    _rank_chunks, working_query, merged, top_k, use_reranker
                )
            except Exception as exc:
                logger.warning("_rank_chunks failed: %s", exc)
                final_chunks = merged[:top_k]
        else:
            final_chunks = []

        agentic_stats["loops"] = loops

        # ── SPYDER sufficiency check ──────────────────────────────────────────
        if not settings.SPYDER_ENABLED:
            logger.debug("SPYDER disabled — stopping after loop %d", loops)
            break

        if loops >= max_loops:
            logger.info("AGENTIC_MAX_LOOPS=%d reached — stopping", max_loops)
            break

        await _emit("spyder", {"loop": loops, "chunks": len(final_chunks)})

        spyder_result = await spyder_agent.judge(working_query, final_chunks)
        logger.info(
            "SPYDER loop=%d: sufficient=%s confidence=%.2f",
            loops, spyder_result["sufficient"], spyder_result["confidence"],
        )

        # Stop conditions (any one is sufficient)
        if spyder_result["sufficient"]:
            break
        if spyder_result["confidence"] >= settings.SPYDER_MIN_CONFIDENCE:
            break
        if not spyder_result.get("reframed_query"):
            break

        # Refine and loop
        working_query = spyder_result["reframed_query"]
        sub_queries = []  # sub_queries only used on the first pass (RAVEN output)
        logger.info("SPYDER refinement: new query=%r", working_query[:80])

    return final_chunks, agentic_stats
