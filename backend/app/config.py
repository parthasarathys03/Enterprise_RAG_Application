from pydantic_settings import BaseSettings
from pydantic import field_validator
from urllib.parse import quote_plus
import json


class Settings(BaseSettings):
    # ── Supabase ──────────────────────────────────────────────
    SUPABASE_HOST: str
    SUPABASE_PORT: int
    SUPABASE_DB: str
    SUPABASE_USER: str
    SUPABASE_PASSWORD: str
    SUPABASE_SCHEMA: str
    SUPABASE_URL: str
    SUPABASE_ANON_KEY: str
    SUPABASE_SERVICE_KEY: str
    SUPABASE_STORAGE_BUCKET: str
    DB_SSLMODE: str

    # ── CDAC Gemma 4 ──────────────────────────────────────────
    GEMMA4_BASE_URL: str
    GEMMA4_API_KEY: str = ""
    GEMMA4_MODEL_NAME: str
    GEMMA4_TIMEOUT_SECONDS: int
    GEMMA4_CONNECT_TIMEOUT_SECONDS: int
    GEMMA4_MAX_RETRIES: int
    GEMMA4_MAX_TOKENS: int
    GEMMA4_MAX_CONCURRENT: int
    INTENT_USE_LLM: bool

    # ── Embeddings / Reranker ─────────────────────────────────
    BGE_MODEL_NAME: str
    RERANKER_NAME: str
    EMBEDDING_BATCH_SIZE: int
    EMBEDDING_DEVICE: str

    # ── Redis / Celery ────────────────────────────────────────
    REDIS_URL: str
    CELERY_BROKER_URL: str
    CELERY_RESULT_BACKEND: str

    # ── Neo4j (optional — disabled unless NEO4J_ENABLED=true) ─
    NEO4J_ENABLED: bool = False
    NEO4J_URI: str = ""
    NEO4J_USER: str = ""
    NEO4J_PASSWORD: str = ""

    # ── Agentic RAG (Feature 1.1) — all default OFF/conservative ─
    AGENTIC_RAG_ENABLED: bool = False
    RAVEN_ENABLED: bool = True
    HYBRID_SEARCH_ENABLED: bool = True
    SPYDER_ENABLED: bool = True
    AGENTIC_MAX_LOOPS: int = 2
    SPYDER_MIN_CONFIDENCE: float = 0.6
    HYBRID_RRF_K: int = 60

    # ── App ───────────────────────────────────────────────────
    APP_ENV: str
    LOG_LEVEL: str
    MAX_UPLOAD_SIZE_MB: int
    CORS_ORIGINS: list[str]

    # ── Chunking ──────────────────────────────────────────────
    CHUNK_SIZE_TOKENS: int
    CHUNK_OVERLAP_TOKENS: int
    MIN_CHUNK_SIZE_TOKENS: int

    # ── Docling parsing ───────────────────────────────────────
    DOCLING_DO_OCR: bool
    DOCLING_DO_TABLE_STRUCTURE: bool
    DOCLING_IMAGES_SCALE: float

    # ── Multi-format ingestion (Feature 1.2) ──────────────────
    ALLOWED_UPLOAD_EXTS: list[str] = [".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm", ".md"]
    XLSX_MAX_ROWS_PER_SHEET: int = 5000

    # ── Scalable table vectorization (Feature 1.5) ────────────
    # Child row-window chunking knobs
    TABLE_CHUNK_MAX_TOKENS: int = 256          # approximate token budget per child window
    TABLE_CHUNK_MAX_ROWS: int = 25             # hard row-count cap per window
    TABLE_CHUNK_OVERLAP_ROWS: int = 0          # rows to repeat between consecutive windows
    TABLE_MAX_WINDOWS_PER_TABLE: int = 200     # cap windows/table; excess → coarser windows
    # Enable ANN search over table_chunk_store (child) instead of parent-only table_store
    TABLE_CHILD_SEARCH_ENABLED: bool = True
    # Reserved for future exact-value/aggregation JSONB path (structured query)
    TABLE_STRUCTURED_PATH_ENABLED: bool = True

    # ── Staged ingestion (Feature 1.6) ────────────────────────
    # Master flag — False (default) keeps the original monolithic ingest_document
    # task so existing deployments are unaffected.  Set True to enable the
    # two-task chain (parse_document_task → chunk_embed_store_task).
    INGESTION_STAGED_ENABLED: bool = False
    # Bucket for staging blobs.  Empty string → fall back to SUPABASE_STORAGE_BUCKET
    # so a single-bucket deployment works with zero extra config.
    PARSE_STAGING_BUCKET: str = ""
    # 0 = delete staging blobs immediately after embed task succeeds.
    # N > 0 = keep for N days (manual / scheduled cleanup).
    PARSE_STAGING_RETENTION_DAYS: int = 0
    # Celery rate limit for the embed queue (Celery rate_limit format: "N/m", "N/h").
    EMBED_QUEUE_RATE_LIMIT: str = "10/m"
    # Concurrency hints (used in worker launch docs; not applied programmatically
    # here — pass -c <N> to the celery worker command).
    PARSE_QUEUE_CONCURRENCY: int = 4
    EMBED_QUEUE_CONCURRENCY: int = 1

    # ── Full GraphRAG (Feature 1.3) ───────────────────────────
    # Master flag — False (default) keeps existing lightweight entity graph.
    # Set True to enable Chunk nodes, typed entity relations, communities,
    # local/global graph search. Requires NEO4J_ENABLED=True and a reachable Neo4j.
    GRAPHRAG_ENABLED: bool = False
    # Extract entities/relationships per chunk (True) or doc-level fallback (False).
    GRAPHRAG_EXTRACT_PER_CHUNK: bool = True
    # Beyond this many chunks, fall back to doc-level extraction (cost ceiling).
    GRAPHRAG_MAX_CHUNKS_PER_DOC: int = 200
    # Worker-side ThreadPoolExecutor concurrency for parallel Gemma extraction calls.
    GRAPHRAG_EXTRACT_CONCURRENCY: int = 4
    # Max entities to extract per chunk (or per doc in fallback mode).
    GRAPHRAG_ENTITIES_PER_CHUNK: int = 15
    # Community detection algorithm: "louvain" (python-louvain) or "label_propagation".
    GRAPHRAG_COMMUNITY_ALGO: str = "louvain"
    # Minimum seconds between community recompute runs (debounce).
    GRAPHRAG_COMMUNITY_MIN_INTERVAL_SEC: int = 1800
    # Also rebuild if dirty doc count reaches this threshold before the interval.
    GRAPHRAG_COMMUNITY_DIRTY_DOCS: int = 5
    # Hops to traverse in local neighborhood search (1 = entity + 1-hop neighbours).
    GRAPHRAG_LOCAL_HOPS: int = 1
    # Max entities to extract from the query for local search.
    GRAPHRAG_LOCAL_TOP_ENTITIES: int = 10
    # Max communities to consider in global map-reduce search.
    GRAPHRAG_GLOBAL_MAX_COMMUNITIES: int = 8

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors(cls, v):
        if isinstance(v, str):
            return json.loads(v)
        return v

    @property
    def database_url(self) -> str:
        return (
            f"postgresql://{self.SUPABASE_USER}:{quote_plus(self.SUPABASE_PASSWORD)}"
            f"@{self.SUPABASE_HOST}:{self.SUPABASE_PORT}/{self.SUPABASE_DB}"
        )

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    class Config:
        env_file = ("../.env", ".env")  # root .env first, local override second
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
