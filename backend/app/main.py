import asyncio
import concurrent.futures
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.core.logging import setup_logging
from app.api.routes import health, ingestion, documents, query, chats

setup_logging()
logger = logging.getLogger(__name__)

# Workers for asyncio.to_thread() calls (DB retrieval + reranker).
# Sized small: each blocked thread holds memory; 6 covers burst concurrency
# without exhausting a development machine.
_QUERY_THREAD_POOL_SIZE = 6


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-create the thread pool and warm all threads NOW — before any model
    # loads into this process.
    #
    # On Windows, each thread reserves ~1 MB of stack space from the page file.
    # If we defer thread creation until the first request (by which point the
    # BGE model has loaded 1.3 GB), there may not be enough page-file space left
    # → OS error 1455 "paging file too small".  Creating threads first (costs
    # ~6 MB total) while virtual memory is still plentiful avoids this entirely.
    #
    # BGE / reranker still load lazily on the first real query — we deliberately
    # do NOT pre-warm them here because PyTorch model loading holds the GIL and
    # would starve the event loop during the 30-60 s load window.
    loop = asyncio.get_running_loop()
    pool = concurrent.futures.ThreadPoolExecutor(
        max_workers=_QUERY_THREAD_POOL_SIZE,
        thread_name_prefix="manthan-query",
    )
    # Submit trivial tasks to every worker slot so all threads are spawned now.
    futures = [pool.submit(lambda: None) for _ in range(_QUERY_THREAD_POOL_SIZE)]
    concurrent.futures.wait(futures, timeout=10)
    loop.set_default_executor(pool)
    logger.info("Query thread pool ready (%d threads pre-created)", _QUERY_THREAD_POOL_SIZE)

    yield

    pool.shutdown(wait=False)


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
