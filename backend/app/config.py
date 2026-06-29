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
