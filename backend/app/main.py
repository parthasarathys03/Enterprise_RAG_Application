from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.core.logging import setup_logging
from app.api.routes import health, ingestion, documents, query

setup_logging()

app = FastAPI(
    title="MANTHAN RAG API",
    description="Enterprise Agentic RAG — ingestion pipeline for multi-store document intelligence",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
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
