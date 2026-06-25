import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.core.logging import setup_logging
from app.api.routes import health, ingestion, documents, query, chats

setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # BGE embedding + reranker models load lazily on first query in the API
    # process. Do NOT pre-warm them here — PyTorch model loading holds the
    # Python GIL, which starves the asyncio event loop and causes ECONNRESET
    # for all concurrent requests during the 30-60s load time.
    # (Models are pre-warmed at startup inside the Celery worker instead.)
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
app.include_router(chats.router, prefix="/api/v1/chats", tags=["chats"])


@app.get("/", include_in_schema=False)
def root():
    return {"service": "MANTHAN RAG API", "version": "1.0.0", "docs": "/api/docs"}
