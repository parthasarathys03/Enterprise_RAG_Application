import sys

from celery import Celery
from app.config import settings

celery_app = Celery(
    "manthan_rag",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["app.services.ingestion_orchestrator"],
)

celery_app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    task_track_started=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    broker_connection_retry_on_startup=True,
    task_routes={
        "app.services.ingestion_orchestrator.ingest_document": {"queue": "ingestion"},
    },
)

# Windows: the default 'prefork' pool uses billiard multiprocessing with
# shared-memory semaphores that Windows blocks (PermissionError WinError 5),
# crashing every worker child so tasks hang forever in the queue. Force the
# 'solo' pool on Windows so tasks run in the main process. Linux/Docker keep
# prefork for concurrency.
if sys.platform == "win32":
    celery_app.conf.worker_pool = "solo"
