import logging
from supabase import create_client

logger = logging.getLogger(__name__)


def _client():
    from app.config import settings
    return create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_KEY)


def upload_file(bucket: str, path: str, content: bytes, content_type: str = "application/pdf") -> str:
    """Upload bytes to Supabase Storage. Returns the storage path."""
    _client().storage.from_(bucket).upload(
        path=path,
        file=content,
        file_options={"content-type": content_type, "upsert": "false"},
    )
    logger.info("Uploaded to storage: %s/%s", bucket, path)
    return path


def download_file(bucket: str, path: str) -> bytes:
    """Download a file from Supabase Storage. Returns raw bytes."""
    data = _client().storage.from_(bucket).download(path)
    logger.info("Downloaded from storage: %s/%s (%d bytes)", bucket, path, len(data))
    return data
