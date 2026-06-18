import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.core.logging import setup_logging
from app.api.routes import health, ingestion, documents, query

setup_logging()
logger = logging.getLogger(__name__)


def _warm_query_models() -> None:
    """Pre-load the embedding + reranker models used by the query pipeline so the
    first user query doesn't pay a ~7s cold-load (which made the browser request
    time out). Runs in a background thread so server startup isn't blocked."""
    try:
        from app.services import embedding_service, reranker_service
        embedding_service.warmup()
        reranker_service.warmup()
        logger.info("Query models warmed up — first query will be fast.")
    except Exception as exc:
        logger.warning("Model warmup failed (will load lazily on first query): %s", exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_warm_query_models, daemon=True).start()
    yield


app = FastAPI(
    title="MANTHAN RAG API",
    description="Enterprise Agentic RAG — ingestion pipeline for multi-store document intelligence",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api/v1")
app.include_router(ingestion.router, prefix="/api/v1/ingest", tags=["ingestion"])
app.include_router(documents.router, prefix="/api/v1/documents", tags=["documents"])
app.include_router(query.router, prefix="/api/v1", tags=["query"])


@app.get("/", include_in_schema=False)
def root():
    return {"service": "MANTHAN RAG API", "version": "1.0.0", "docs": "/api/docs"}
