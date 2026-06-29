import logging
import math
import os

from app.config import settings

logger = logging.getLogger(__name__)

# MiniLM-L-6-v2 scores ~40 pairs in ~0.3s on CPU — fast enough for the query path.
# Use at most 40 candidates and truncate each pair at 256 tokens.
MAX_RERANK_CANDIDATES = 40
RERANK_MAX_LENGTH = 256

_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        import torch
        from sentence_transformers import CrossEncoder

        cpu_count = os.cpu_count() or 4
        torch.set_num_threads(cpu_count)

        logger.info("Loading reranker: %s (threads=%d)", settings.RERANKER_NAME, cpu_count)
        _reranker = CrossEncoder(settings.RERANKER_NAME, max_length=RERANK_MAX_LENGTH)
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
    """Re-rank candidates using MiniLM CrossEncoder. Falls back to distance order on error."""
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

        # MiniLM returns raw logits — normalise to [0, 1] with sigmoid
        for chunk, raw in zip(pool, raw_scores):
            chunk.relevance_score = _sigmoid(float(raw))

        return sorted(pool, key=lambda c: c.relevance_score, reverse=True)[:top_k]

    except Exception as e:
        logger.warning("Reranker failed, using distance order: %s", e)
        for chunk in candidates:
            chunk.relevance_score = max(0.0, 1.0 - chunk.distance)
        return sorted(candidates, key=lambda c: c.relevance_score, reverse=True)[:top_k]
