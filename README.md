# MANTHAN RAG — Enterprise Agentic RAG

Multi-retriever document intelligence system for Policy, Financial, Legal, Entity & Research queries.

## Architecture

```
PDF Upload → Docling Parse → Gemma 4 26B Router → BGE Embeddings → Supabase Stores
                                                                   ↓
             policy     → vector_store (PgVector HNSW, 1024-dim)
             financial  → table_store  (JSON tables + embeddings)
             legal      → clause_store (clause boundaries + risk metadata)
             research   → document_store (chunks + citations)
             entity     → vector_store  (Phase 1) / Neo4j (Phase 2)
```

## Tech Stack

| Component | Technology |
|---|---|
| LLM Router | Gemma 4 26B (CDAC server) |
| Embeddings | BAAI/bge-large-en-v1.5 (1024-dim, local) |
| Document Parse | Docling (OCR + table extraction) |
| Primary DB | Supabase PostgreSQL + pgvector |
| Schema | `manthan_rag_working` |
| Backend | FastAPI + Celery + Redis |
| Frontend | Next.js 14 + Tailwind CSS |

## Quick Start

### 1. Apply the Database Schema

Open Supabase SQL Editor and run:

```
backend/app/db/migrations/001_initial_schema.sql
```

### 2. Configure Environment

```bash
cp .env.example backend/.env
# Fill in SUPABASE_PASSWORD, GEMMA4_BASE_URL, etc.
```

### 3. Start with Docker

```bash
docker-compose up
```

- API: http://localhost:8000/api/docs
- Frontend: http://localhost:3000

### 4. Start Manually (Development)

**Backend:**
```bash
cd backend
python -m venv .venv 
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
# In a second terminal:
celery -A app.core.background_tasks worker --loglevel=info
```

**Frontend:**
```bash
cd frontend
npm install
npm run dev
```

**Redis (required for Celery):**
```bash
docker run -d -p 6379:6379 redis:7-alpine
```

## Run Tests

```bash
cd backend
pytest tests/ -v
# Skip slow embedding tests (require BGE model download):
pytest tests/ -v -m "not slow"
```

## Database Schema

| Table | Purpose | Document Type |
|---|---|---|
| `document_registry` | Central document registry | All |
| `vector_store` | Semantic text chunks (HNSW) | policy, entity |
| `table_store` | Structured tables as JSON | financial |
| `clause_store` | Legal clauses with risk metadata | legal |
| `document_store` | Research chunks with citations | research |
| `ingestion_jobs` | Pipeline stage tracking | All |
| `document_overview` | View with chunk counts | All |

## Ingestion Pipeline Stages

```
uploaded → parsing → routing → chunking → embedding → storing → completed
```

Poll `GET /api/v1/ingest/status/{job_id}` for live progress (the frontend polls every 2s).

## Phase 2 (Retrieval — Coming Next)

- Query interface with natural language input
- BGE Re-Ranker (bge-reranker-large)
- Per-type retrievers (Vector, Table, Clause, Graph, Multi-Hop)
- Gemma 4 reasoning + answer synthesis with citations
- Neo4j Graph Store for entity documents
