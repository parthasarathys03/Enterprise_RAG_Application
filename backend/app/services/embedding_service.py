"""
BGE embedding service.
Model: BAAI/bge-large-en-v1.5 (1024-dim, requires instruction prefix).

IMPORTANT: Initialize at module level so the Celery worker loads the model once
on startup (~1.3GB download on first run). Never instantiate inside a task function.
"""
import logging

import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

# Passage prefix required by bge-large-en-v1.5 for document embedding
PASSAGE_PREFIX = "Represent this sentence: "
# Query prefix for retrieval (Phase 2)
QUERY_PREFIX = "Represent this question for searching relevant passages: "

_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        logger.info("Loading BGE embedding model: %s (device=%s)", settings.BGE_MODEL_NAME, settings.EMBEDDING_DEVICE)
        _model = SentenceTransformer(settings.BGE_MODEL_NAME, device=settings.EMBEDDING_DEVICE)
        logger.info("BGE model loaded.")
    return _model


def embed_passages(texts: list[str]) -> np.ndarray:
    """
    Embed a list of passage texts for storage.
    Returns float32 array of shape (len(texts), 1024), L2-normalized.
    """
    if not texts:
        return np.empty((0, 1024), dtype=np.float32)

    model = _get_model()
    prefixed = [PASSAGE_PREFIX + t for t in texts]

    embeddings = model.encode(
        prefixed,
        batch_size=settings.EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return embeddings.astype(np.float32)


def embed_query(query: str) -> np.ndarray:
    """
    Embed a single query string for similarity search (Phase 2).
    Returns float32 array of shape (1024,).
    """
    model = _get_model()
    prefixed = QUERY_PREFIX + query
    embedding = model.encode(
        prefixed,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return embedding.astype(np.float32)


def warmup() -> None:
    """Pre-load the model at worker startup to avoid cold start on first task."""
    _get_model()
    logger.info("Embedding model warmed up.")
