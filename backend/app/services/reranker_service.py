import logging
import math
import os

# HF's Xet CDN (cas-bridge.xethub.hf.co) is unreliable here and the default
# 10s read timeout aborts the 2.24 GB reranker download mid-stream. Force the
# plain HTTP backend and a generous timeout so the first cold download of
# BAAI/bge-reranker-large completes instead of looping on retries.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from app.config import settings

logger = logging.getLogger(__name__)

# bge-reranker-large on CPU costs ~1.5s per (query, chunk) pair at full 512-token
# length. Two levers keep query latency low without hurting result quality:
#   MAX_RERANK_CANDIDATES — only re-rank the closest N by vector distance; the
#     tail is already low-similarity, so reranking it wastes CPU.
#   RERANK_MAX_LENGTH — truncate each pair to this many tokens. 256 keeps enough
#     signal for relevance scoring while roughly halving inference time.
MAX_RERANK_CANDIDATES = 12
RERANK_MAX_LENGTH = 256

_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        import torch
        from sentence_transformers import CrossEncoder

        # Use all physical cores for CPU inference (default is often 1 thread).
        cpu_count = os.cpu_count() or 4
        torch.set_num_threads(cpu_count)

        logger.info("Loading BGE reranker: %s (threads=%d, max_length=%d)",
                    settings.BGE_RERANKER_NAME, cpu_count, RERANK_MAX_LENGTH)
        _reranker = CrossEncoder(settings.BGE_RERANKER_NAME, max_length=RERANK_MAX_LENGTH)
        logger.info("Reranker ready")
    return _reranker


def warmup() -> None:
    """Pre-load the reranker so the first query doesn't pay the load cost."""
    _get_reranker()
    logger.info("Reranker warmed up.")


def _sigmoid(x: float) -> float:
    """Map raw CrossEncoder logit to [0, 1]."""
    return 1.0 / (1.0 + math.exp(-x))


def rerank(query: str, candidates: list, top_k: int = 5) -> list:
    """Re-rank candidates using BGE CrossEncoder. Falls back to distance order on error."""
    if not candidates:
        return []

    if len(candidates) <= top_k:
        for chunk in candidates:
            chunk.relevance_score = max(0.0, 1.0 - chunk.distance)
        return sorted(candidates, key=lambda c: c.relevance_score, reverse=True)

    # Only re-rank the closest candidates by vector distance. The remaining
    # tail is already low-similarity; scoring it on CPU just adds latency.
    # Candidates arrive sorted by distance from the retriever.
    pool = candidates[:MAX_RERANK_CANDIDATES]

    try:
        model = _get_reranker()
        pairs = [(query, chunk.text) for chunk in pool]
        raw_scores = model.predict(pairs, show_progress_bar=False)

        # bge-reranker-large returns raw logits — normalise to [0, 1] with sigmoid
        for chunk, raw in zip(pool, raw_scores):
            chunk.relevance_score = _sigmoid(float(raw))

        return sorted(pool, key=lambda c: c.relevance_score, reverse=True)[:top_k]

    except Exception as e:
        logger.warning("Reranker failed, using distance order: %s", e)
        for chunk in candidates:
            chunk.relevance_score = max(0.0, 1.0 - chunk.distance)
        return sorted(candidates, key=lambda c: c.relevance_score, reverse=True)[:top_k]
