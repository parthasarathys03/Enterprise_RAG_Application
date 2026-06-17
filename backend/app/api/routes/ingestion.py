import logging
import uuid

from fastapi import APIRouter, File, UploadFile, HTTPException, status

from app.config import settings
from app.core.exceptions import FileTooLargeError, InvalidFileTypeError, JobNotFoundError
from app.db.connection import get_db
from app.models.responses import UploadResponse, JobStatusResponse

logger = logging.getLogger(__name__)
router = APIRouter()

ALLOWED_MIME_TYPES = {"application/pdf"}


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(file: UploadFile = File(...)):
    """
    Accept a PDF file, persist it, register it in document_registry,
    create an ingestion_jobs row, and dispatch the Celery pipeline task.
    """
    # ── Validate ──────────────────────────────────────────────
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise InvalidFileTypeError(file.content_type or "unknown")

    content = await file.read()
    file_size = len(content)

    if file_size > settings.max_upload_bytes:
        size_mb = file_size / (1024 * 1024)
        raise FileTooLargeError(size_mb, settings.MAX_UPLOAD_SIZE_MB)

    # ── Upload to Supabase Storage ────────────────────────────
    safe_name = f"{uuid.uuid4()}.pdf"
    storage_path = f"documents/{safe_name}"
    bucket = settings.SUPABASE_STORAGE_BUCKET

    try:
        from app.services.supabase_storage import upload_file
        upload_file(bucket, storage_path, content, file.content_type or "application/pdf")
    except Exception as exc:
        logger.error("Storage upload failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to upload file to storage",
        )

    # ── Register document ─────────────────────────────────────
    document_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())

    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO manthan_rag_working.document_registry
                    (id, filename, original_filename, file_size_bytes, mime_type,
                     storage_path, storage_bucket, status)
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'uploaded')
                """,
                (document_id, safe_name, file.filename, file_size, file.content_type,
                 storage_path, bucket),
            )
            cur.execute(
                """
                INSERT INTO manthan_rag_working.ingestion_jobs
                    (id, document_id, current_stage)
                VALUES (%s, %s, 'queued')
                """,
                (job_id, document_id),
            )

    # ── Dispatch Celery task ──────────────────────────────────
    try:
        from app.services.ingestion_orchestrator import ingest_document
        task = ingest_document.apply_async(
            args=[document_id, storage_path, job_id],
            task_id=job_id,
        )
        # Store Celery task ID back in ingestion_jobs
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE manthan_rag_working.ingestion_jobs SET celery_task_id = %s WHERE id = %s",
                    (task.id, job_id),
                )
    except Exception as exc:
        logger.error("Failed to dispatch ingestion task for %s: %s", document_id, exc)
        with get_db() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """UPDATE manthan_rag_working.document_registry
                       SET status = 'failed', error_stage = 'dispatch', error_message = %s
                       WHERE id = %s""",
                    (str(exc), document_id),
                )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to start ingestion pipeline",
        )

    return UploadResponse(
        document_id=document_id,
        job_id=job_id,
        filename=file.filename or safe_name,
    )


@router.get("/status/{job_id}", response_model=JobStatusResponse)
def get_job_status(job_id: str):
    """Poll the ingestion pipeline progress for a given job_id."""
    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, document_id, current_stage, stage_progress,
                       total_chunks, processed_chunks, stage_timings,
                       error_message, queued_at, started_at, completed_at, duration_seconds
                FROM manthan_rag_working.ingestion_jobs
                WHERE id = %s
                """,
                (job_id,),
            )
            row = cur.fetchone()

    if not row:
        raise JobNotFoundError(job_id)

    return JobStatusResponse(
        job_id=str(row[0]),
        document_id=str(row[1]),
        current_stage=row[2],
        stage_progress=row[3] or 0,
        total_chunks=row[4],
        processed_chunks=row[5] or 0,
        stage_timings=row[6] or {},
        error_message=row[7],
        queued_at=row[8],
        started_at=row[9],
        completed_at=row[10],
        duration_seconds=row[11],
    )
