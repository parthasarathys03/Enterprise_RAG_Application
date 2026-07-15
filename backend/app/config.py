from pydantic_settings import BaseSettings
from pydantic import field_validator
from urllib.parse import quote_plus
import json


class Settings(BaseSettings):
    # ── Supabase ──────────────────────────────────────────────
    SUPABASE_HOST: str = ""
    SUPABASE_PORT: int = 6543
    SUPABASE_DB: str = ""
    SUPABASE_USER: str = ""
    SUPABASE_PASSWORD: str = ""
    SUPABASE_SCHEMA: str = "manthan_rag_working"
    SUPABASE_URL: str = ""
    SUPABASE_ANON_KEY: str = ""
    SUPABASE_SERVICE_KEY: str = ""
    SUPABASE_STORAGE_BUCKET: str = "rag-documents"
    DB_SSLMODE: str = "require"

    # ── CDAC Gemma 4 ──────────────────────────────────────────
    GEMMA4_BASE_URL: str = ""
    GEMMA4_API_KEY: str = ""
    GEMMA4_MODEL_NAME: str = "gemma-4-27b-it"
    GEMMA4_TIMEOUT_SECONDS: int = 120          # read timeout (model generation)
    GEMMA4_CONNECT_TIMEOUT_SECONDS: int = 10   # fail fast when the endpoint is down
    GEMMA4_MAX_RETRIES: int = 2                # retries on transient 5xx / connect errors
    GEMMA4_MAX_TOKENS: int = 800               # 800 tokens covers most RAG answers; 2048 caused ~3× latency
    # Max parallel Gemma calls from the async query path. Excess requests queue
    # rather than flooding the CDAC endpoint with parallel connections.
    GEMMA4_MAX_CONCURRENT: int = 5
    # Use the LLM to classify query intent (which stores to search). Off by
    # default: it adds a full Gemma round-trip on the critical path, and the
    # rule-based fallback is instant and recall-safe (searches all stores when
    # ambiguous). Turn on only if store routing precision matters more than latency.
    # With INTENT_USE_SEMANTIC_ROUTER on (default), Gemma is only ever reached
    # as the last-resort tier for queries neither rules nor the embedding
    # router could confidently classify — see intent_service.classify_intent.
    INTENT_USE_LLM: bool = False
    # Embedding-centroid store router (semantic_router.py) — classifies the
    # query by cosine similarity against per-store prototype embeddings. Reuses
    # the query embedding retrieve() already computes, so it adds no extra
    # model call or network round-trip. On by default: strictly cheaper and
    # more robust to paraphrasing than the keyword-only rule fallback.
    INTENT_USE_SEMANTIC_ROUTER: bool = True
    # Below this cosine similarity to every store's centroid, the query is
    # considered ambiguous — search all stores (recall-safe) rather than trust
    # a low-similarity match.
    INTENT_SEMANTIC_MIN_SIMILARITY: float = 0.30
    # Similarity gap between the best- and second-best-matching store needed to
    # call it an unambiguous single-store match. Below this gap, all stores
    # within the margin of the top score are returned together.
    INTENT_SEMANTIC_MARGIN: float = 0.05

    # ── Embeddings / Reranker ─────────────────────────────────
    BGE_MODEL_NAME: str = "BAAI/bge-large-en-v1.5"
    RERANKER_NAME: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_DEVICE: str = "cpu"

    # ── Redis / Celery ────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/1"

    # ── Neo4j (optional — disabled unless NEO4J_ENABLED=true) ─
    # Graph features no-op until opted in, so nothing breaks when Neo4j isn't running.
    # For Neo4j Aura: URI is neo4j+s://<id>.databases.neo4j.io,
    # NEO4J_USERNAME and NEO4J_DATABASE are both the instance ID.
    NEO4J_ENABLED: bool = False
    NEO4J_URI: str = ""
    NEO4J_USERNAME: str = ""
    NEO4J_PASSWORD: str = ""
    NEO4J_DATABASE: str = ""

    # ── Multi-hop retrieval (entity-chained cross-document expansion) ─
    # Bounded hop count for retriever_service.graph_expanded_chunks(): each hop
    # mines entities from the query + newly discovered chunk text, then pulls
    # documents connected via those entities. 0 disables expansion entirely.
    MULTI_HOP_MAX_HOPS: int = 2
    MULTI_HOP_MAX_RELATED_DOCS: int = 5
    MULTI_HOP_PER_DOC_TOP_K: int = 5

    # ── Agentic RAG (Feature 1.1) — all default OFF/conservative ─
    AGENTIC_RAG_ENABLED: bool = False
    RAVEN_ENABLED: bool = True
    HYBRID_SEARCH_ENABLED: bool = True
    SPYDER_ENABLED: bool = True
    AGENTIC_MAX_LOOPS: int = 2
    SPYDER_MIN_CONFIDENCE: float = 0.6
    HYBRID_RRF_K: int = 60
    # Run hybrid semantic+keyword retrieval in the CLASSIC (non-agentic) query
    # path — no RAVEN/SPYDER loop, just hybrid_retrieve() in place of
    # retriever_service.retrieve(). Independent of AGENTIC_RAG_ENABLED.
    # False (default) = classic path behavior byte-identical to before.
    HYBRID_IN_CLASSIC_PATH: bool = False

    # ── Retrieval cache (additive, opt-in) ────────────────────
    # Master flag — False (default) means embed_query()/retrieve() behave
    # exactly as before this module existed; retrieval_cache is never imported.
    RETRIEVAL_CACHE_ENABLED: bool = False
    # Query-embedding cache: safe whenever the master flag is on — a cached
    # embedding is never stale (BGE is static/deterministic). TTL is memory
    # housekeeping only, not correctness.
    RETRIEVAL_CACHE_EMBEDDINGS_ENABLED: bool = True
    RETRIEVAL_CACHE_EMBEDDING_TTL_SECONDS: int = 21600   # 6h
    RETRIEVAL_CACHE_EMBEDDING_MAX_ENTRIES: int = 5000    # ~21 MB ceiling
    # Full-retrieve()-result cache: OFF by default even when the master flag
    # is on — results depend on live DB state, so a just-ingested document can
    # stay hidden for up to RESULT_TTL seconds. Opt in only if that staleness
    # window is acceptable.
    RETRIEVAL_CACHE_RESULTS_ENABLED: bool = False
    RETRIEVAL_CACHE_RESULT_TTL_SECONDS: int = 90
    RETRIEVAL_CACHE_RESULT_MAX_ENTRIES: int = 500

    # ── App ───────────────────────────────────────────────────
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    MAX_UPLOAD_SIZE_MB: int = 100
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://localhost:3001"]

    # ── Chunking ──────────────────────────────────────────────
    CHUNK_SIZE_TOKENS: int = 512
    CHUNK_OVERLAP_TOKENS: int = 64       # retained; used only on the legacy fixed-size path
    MIN_CHUNK_SIZE_TOKENS: int = 50

    # ── Semantic chunking (LlamaIndex-style breakpoint detection) ─────────────
    # Master toggle — False restores the old fixed-size sentence-overlap path.
    # Defaults MUST be present so a missing .env key never kills worker boot.
    CHUNK_USE_SEMANTIC: bool = True
    # Cosine-distance percentile above which a sentence boundary becomes a chunk
    # break.  95 = cut only the top 5 % most dissimilar consecutive sentences.
    CHUNK_SEMANTIC_BREAKPOINT_PERCENTILE: int = 95
    # Hard ceiling on chunk size (tokens).  Chunks that exceed this are
    # force-split at the next-best interior breakpoint.
    CHUNK_MAX_TOKENS: int = 1024
    # How many chunks to send to Gemma per enrichment call.  Larger batches
    # reduce API round-trips; smaller batches lower per-call latency variance.
    CHUNK_ENRICH_BATCH_SIZE: int = 8

    # ── Docling parsing ───────────────────────────────────────
    # OCR is the dominant parsing cost (~180s for a 5-page image/table-heavy
    # PDF on CPU). Keep it on for scanned docs; set DOCLING_DO_OCR=false to
    # parse text-layer PDFs in seconds. images_scale trades crop quality for
    # render speed (2.0 = sharp but slow, 1.0 = fast).
    DOCLING_DO_OCR: bool = True
    DOCLING_DO_TABLE_STRUCTURE: bool = True
    DOCLING_IMAGES_SCALE: float = 2.0

    # ── Image pre-filter (before the VLM) ─────────────────────
    # A cheap PIL/numpy pipeline decides SKIP / OCR_ONLY / VLM_PROCESSED so the
    # expensive VLM (and OCR) is not run on junk (logos, icons, blanks,
    # separators, duplicates). Fail-open: any error defaults to VLM_PROCESSED so
    # an informative image is never dropped by a filter bug. Tunable thresholds:
    PREFILTER_ENABLED: bool = True
    PREFILTER_MIN_DIM: int = 24            # px; smaller on either side -> tiny -> skip
    PREFILTER_MIN_AREA: int = 1600         # px^2 (40x40); below -> tiny -> skip
    PREFILTER_BLANK_STD: float = 6.0       # grayscale std below -> blank -> skip
    PREFILTER_SEPARATOR_ASPECT: float = 12.0   # max/min dim above + thin -> separator
    PREFILTER_SEPARATOR_THIN_DIM: int = 40     # px; short side of a wide separator bar
                                               # (> MIN_DIM so it isn't pre-empted by 'tiny')
    PREFILTER_DUP_HAMMING: int = 5         # aHash hamming distance <= this -> duplicate
    # Pre-OCR decorative-icon detection (Stage 1) — saves the OCR pass too, not just
    # the VLM call. Deliberately MORE conservative than the post-OCR icon rule
    # (smaller area) because here we cannot confirm "no text" via OCR. Real charts/
    # tables are far larger, so a very small area is a high-confidence decorative
    # signal on its own.
    PREFILTER_VERY_SMALL_AREA: int = 6000      # px^2 (~77x77); below -> obvious icon (no OCR)
    PREFILTER_LOWCOMPLEXITY_EDGE: float = 0.01 # near-flat graphic: almost no edges ...
    PREFILTER_LOWCOMPLEXITY_COLORS: int = 6    # ... and very few colours -> skip pre-OCR
    # Decorative icon/logo = SMALL + (almost) no text. Real charts/tables are far
    # larger (tens of thousands to millions of px^2) and carry axis/cell text, so
    # area+OCR separate them cleanly. Colour count is NOT used: real rasterised
    # icons are antialiased/gradient-filled and can have MANY colours.
    PREFILTER_ICON_MAX_AREA: int = 10000   # px^2 (~100x100); above this -> not a decorative icon
    PREFILTER_ICON_MAX_OCR_CHARS: int = 6  # decorative icon carries ~no text
    PREFILTER_LOWINFO_MAX_OCR_CHARS: int = 8   # low-info skip: almost no text ...
    PREFILTER_LOWINFO_MAX_EDGE: float = 0.02   # ... and almost no structure ...
    PREFILTER_LOWINFO_MAX_COLORS: int = 16     # ... and few colors
    PREFILTER_TEXT_MIN_OCR_CHARS: int = 12     # OCR_ONLY: real text, no visual structure

    # ── Ingestion safety & performance (A+B) ──────────────────
    # Real BGE tokenizer for chunk token counts instead of whitespace word-count.
    # False restores the old len(text.split()) approximation. When True, chunkers
    # count/limit by the actual BGE subword tokenizer so CHUNK_MAX_TOKENS truly holds.
    CHUNK_USE_REAL_TOKENIZER: bool = True
    # Max characters of OCR text appended to the VLM prompt. Unbounded OCR could
    # overflow the model context and silently truncate the useful instructions.
    VLM_OCR_MAX_CHARS: int = 8000
    # Max VLM image analyses in flight at once during ingestion. Bounds pressure on
    # the CDAC endpoint while still overlapping the per-image latency. 1 = sequential.
    VLM_MAX_CONCURRENCY: int = 4
    # Max output tokens for the per-image VLM extraction call (image_analysis_service).
    # Kept separate from GEMMA4_MAX_TOKENS (used by query-answer synthesis, a different
    # call site with different needs). GEMMA4_MAX_TOKENS's own comment notes 2048
    # already caused ~3x latency on this backend — the image call previously hardcoded
    # 4096, which measured at ~293s/image (24+ min for a 5-image document).
    VLM_MAX_TOKENS: int = 1536
    # Run the VLM on Docling-extracted table crops (image + Docling text as OCR
    # evidence) to reconstruct a clean structured table — correct OCR errors,
    # recover missing values, rebuild merged cells. VLM output becomes authoritative
    # for table_store; on any failure the original Docling extraction is kept (no
    # regression). False restores the pre-VLM table-crop behaviour.
    TABLE_VLM_RECONSTRUCT: bool = True
    # Max characters of retrieved context assembled into a synthesis prompt. Keeps
    # the Gemma prompt within a safe context budget (~4 chars/token heuristic).
    SYNTHESIS_CONTEXT_MAX_CHARS: int = 12000

    # ── Multi-format ingestion (Feature 1.2) ──────────────────
    # NOTE: these Feature 1.2–1.6 fields were dropped by a bad merge (161634e)
    # while the code that reads them stayed. A missing field → AttributeError at
    # task runtime (e.g. ingestion_orchestrator.py reads INGESTION_STAGED_ENABLED
    # before the try/except, so the task dies before updating any stage and the
    # job is stuck showing "Queued" forever). Keep them declared with defaults.
    ALLOWED_UPLOAD_EXTS: list[str] = [".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm", ".md"]
    XLSX_MAX_ROWS_PER_SHEET: int = 5000

    # ── Scalable table vectorization (Feature 1.5) ────────────
    # Child row-window chunking knobs
    TABLE_CHUNK_MAX_TOKENS: int = 256          # approximate token budget per child window
    TABLE_CHUNK_MAX_ROWS: int = 25             # hard row-count cap per window
    TABLE_CHUNK_OVERLAP_ROWS: int = 0          # rows to repeat between consecutive windows
    TABLE_MAX_WINDOWS_PER_TABLE: int = 200     # cap windows/table; excess → coarser windows
    # Cap on how many child row-windows from the SAME table_id may survive the
    # per-table dedup step in one query result (retrieval-time, not ingestion-time
    # like TABLE_MAX_WINDOWS_PER_TABLE above). Keeps the top-K closest windows per
    # table_id instead of collapsing to a single best window, so a wide table with
    # multiple genuinely relevant row-windows isn't reduced to just one. Still
    # subject to the overall top_k truncation of the final result list.
    TABLE_MAX_WINDOWS_PER_QUERY_RESULT: int = 2
    # Enable ANN search over table_chunk_store (child) instead of parent-only table_store
    TABLE_CHILD_SEARCH_ENABLED: bool = True
    # Exact structured table query engine (Phase 2, additive) — rule-based
    # SUM/AVG/COUNT/MIN/MAX + exact row/column lookup over table_store.json_data,
    # run ALONGSIDE (never instead of) the semantic retrieval+synthesis path.
    # False disables the feature entirely: try_structured_query is never called
    # and response.structured_result stays absent — zero behavior change.
    STRUCTURED_QUERY_ENABLED: bool = True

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
    # Kept comfortably above a typical ingestion burst so a batch upload doesn't
    # force a full-graph resummarize on every document (the interval still bounds
    # staleness). Lower it only if you need communities to refresh mid-burst.
    GRAPHRAG_COMMUNITY_DIRTY_DOCS: int = 25
    # Single-flight lock TTL (seconds). Only one recompute runs at a time; any
    # duplicate or redelivered task within this window skips immediately instead
    # of re-running the (expensive, per-community Gemma) summarization. Must be
    # long enough to cover one full rebuild; auto-expires if the holder crashes.
    GRAPHRAG_COMMUNITY_LOCK_TTL_SEC: int = 900
    # Only communities with at least this many member entities get an LLM
    # summary; smaller ones (singletons/pairs — common with fragmented
    # partitions) get a cheap member-list summary with NO Gemma call. This is
    # the main lever that keeps a recompute from firing one call per community.
    GRAPHRAG_COMMUNITY_MIN_SIZE: int = 3
    # Hard ceiling on Gemma summaries per recompute run. The largest communities
    # are summarized first; the rest fall back to the cheap member-list summary.
    GRAPHRAG_COMMUNITY_MAX_SUMMARIES: int = 40
    # Hops to traverse in local neighborhood search (2 = entity + up to 2-hop neighbours
    # for true multi-hop cross-document reasoning).
    GRAPHRAG_LOCAL_HOPS: int = 2
    # Max entities to extract from the query for local search.
    GRAPHRAG_LOCAL_TOP_ENTITIES: int = 10
    # Max communities to consider in global map-reduce search.
    GRAPHRAG_GLOBAL_MAX_COMMUNITIES: int = 8
    # ── Store-level entity extraction (extends GraphRAG to table/image stores) ─
    # When GRAPHRAG_ENABLED=True, also extract entities from table_store rows.
    # Uses markdown_text if available (GRAPHRAG_TABLE_PREFER_MARKDOWN=True),
    # otherwise falls back to raw_text.
    GRAPHRAG_TABLE_STORE_ENABLED: bool = True
    GRAPHRAG_TABLE_PREFER_MARKDOWN: bool = True
    # When GRAPHRAG_ENABLED=True, also extract entities from image_store rows.
    # Uses structured_content (VLM output) first, then ocr_text.
    # Images with processing_status='SKIPPED' or text shorter than
    # GRAPHRAG_IMAGE_MIN_TEXT_LEN are skipped (no useful signal).
    GRAPHRAG_IMAGE_STORE_ENABLED: bool = True
    GRAPHRAG_IMAGE_MIN_TEXT_LEN: int = 30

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
