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

_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        logger.info("Loading BGE reranker: %s", settings.BGE_RERANKER_NAME)
        _reranker = CrossEncoder(settings.BGE_RERANKER_NAME)
        logger.info("Reranker ready")
    return _reranker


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

    try:
        model = _get_reranker()
        pairs = [(query, chunk.text) for chunk in candidates]
        raw_scores = model.predict(pairs, show_progress_bar=False)

        # bge-reranker-large returns raw logits — normalise to [0, 1] with sigmoid
        for chunk, raw in zip(candidates, raw_scores):
            chunk.relevance_score = _sigmoid(float(raw))

        return sorted(candidates, key=lambda c: c.relevance_score, reverse=True)[:top_k]

    except Exception as e:
        logger.warning("Reranker failed, using distance order: %s", e)
        for chunk in candidates:
            chunk.relevance_score = max(0.0, 1.0 - chunk.distance)
        return sorted(candidates, key=lambda c: c.relevance_score, reverse=True)[:top_k]
