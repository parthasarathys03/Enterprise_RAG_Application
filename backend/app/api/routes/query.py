import time
import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.services import retriever_service, reranker_service, synthesis_service
from app.services.supabase_storage import create_signed_url

logger = logging.getLogger(__name__)
router = APIRouter()

_VALID_DOC_TYPES = {"policy", "financial", "legal", "entity", "research"}


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    document_types: Optional[list] = None
    document_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranker: bool = True


class CitationItem(BaseModel):
    document_id: str
    filename: str
    chunk_text: str
    store_type: str
    relevance_score: float
    page_number: Optional[int] = None
    section_title: Optional[str] = None
    clause_type: Optional[str] = None
    risk_level: Optional[str] = None
    chunk_type: Optional[str] = None
    source_doi: Optional[str] = None
    table_markdown: Optional[str] = None
    image_url: Optional[str] = None
    caption: Optional[str] = None
    ocr_text: Optional[str] = None


def _citation_from_chunk(c, bucket: str) -> "CitationItem":
    image_url = None
    if getattr(c, "image_storage_path", None):
        try:
            image_url = create_signed_url(bucket, c.image_storage_path)
        except Exception as exc:
            logger.warning("Signed URL mint failed for %s: %s", c.image_storage_path, exc)
    return CitationItem(
        document_id=c.document_id,
        filename=c.document_filename,
        chunk_text=c.text,
        store_type=c.store_type,
        relevance_score=round(c.relevance_score, 4),
        page_number=c.page_number,
        section_title=c.section_title,
        clause_type=c.clause_type,
        risk_level=c.risk_level,
        chunk_type=c.chunk_type,
        source_doi=c.source_doi,
        table_markdown=c.table_markdown,
        image_url=image_url,
        caption=getattr(c, "caption", None),
        ocr_text=getattr(c, "ocr_text", None),
    )


class QueryResponse(BaseModel):
    answer: str
    confidence: float
    citations: list[CitationItem]
    retrieval_stats: dict
    query: str
    processing_time_seconds: float
    notes: Optional[str] = None


@router.post("/query", response_model=QueryResponse)
def query_documents(req: QueryRequest):
    start = time.time()

    if req.document_types:
        invalid = set(req.document_types) - _VALID_DOC_TYPES
        if invalid:
            raise HTTPException(status_code=400, detail=f"Invalid document_types: {sorted(invalid)}")

    try:
        _t = time.time()
        retrieved = retriever_service.retrieve(
            query=req.query,
            document_types=req.document_types,
            document_id=req.document_id,
            top_k_per_store=15,
        )
        logger.info("STAGE retrieve: %.2fs (%d chunks)", time.time() - _t, len(retrieved))
    except Exception as e:
        logger.exception("Retrieval failed")
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")

    total_retrieved = len(retrieved)

    if not retrieved:
        return QueryResponse(
            answer=(
                "No relevant documents found. "
                "Please upload relevant documents or try a broader query."
            ),
            confidence=0.0,
            citations=[],
            retrieval_stats={"total_retrieved": 0, "after_reranking": 0, "stores_searched": []},
            query=req.query,
            processing_time_seconds=round(time.time() - start, 2),
        )

    # Re-rank or just score by distance
    if req.use_reranker and len(retrieved) > req.top_k:
        try:
            _t = time.time()
            final_chunks = reranker_service.rerank(req.query, retrieved, top_k=req.top_k)
            logger.info("STAGE rerank: %.2fs", time.time() - _t)
        except Exception as e:
            logger.warning("Reranker error, falling back to distance order: %s", e)
            for c in retrieved:
                c.relevance_score = max(0.0, 1.0 - c.distance)
            final_chunks = retrieved[: req.top_k]
    else:
        for c in retrieved:
            c.relevance_score = max(0.0, 1.0 - c.distance)
        final_chunks = retrieved[: req.top_k]

    stores_searched = list({c.store_type for c in retrieved})

    # Synthesize answer
    try:
        _t = time.time()
        synthesis = synthesis_service.synthesize(req.query, final_chunks)
        logger.info("STAGE synthesize: %.2fs", time.time() - _t)
    except Exception as e:
        logger.exception("Synthesis failed")
        synthesis = {
            "answer": "Answer synthesis failed. Please review the citations below.",
            "confidence": 0.0,
            "sources_used": [],
            "notes": str(e),
        }

    bucket = settings.SUPABASE_STORAGE_BUCKET
    citations = [_citation_from_chunk(c, bucket) for c in final_chunks]

    return QueryResponse(
        answer=synthesis["answer"],
        confidence=synthesis["confidence"],
        citations=citations,
        retrieval_stats={
            "total_retrieved": total_retrieved,
            "after_reranking": len(final_chunks),
            "stores_searched": stores_searched,
        },
        query=req.query,
        processing_time_seconds=round(time.time() - start, 2),
        notes=synthesis.get("notes"),
    )
