import logging
from supabase import create_client

logger = logging.getLogger(__name__)


def _client():
    from app.config import settings
    return create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_KEY)


def upload_file(bucket: str, path: str, content: bytes, content_type: str = "application/pdf") -> str:
    """Upload bytes to Supabase Storage. Returns the storage path.

    Uses upsert so re-ingestion / reprocessing of the same document_id (which
    yields deterministic paths like images/<doc_id>/<idx>.png) overwrites the
    existing object instead of failing with a 409 "already exists"."""
    _client().storage.from_(bucket).upload(
        path=path,
        file=content,
        file_options={"content-type": content_type, "upsert": "true"},
    )
    logger.info("Uploaded to storage: %s/%s", bucket, path)
    return path


def download_file(bucket: str, path: str) -> bytes:
    """Download a file from Supabase Storage. Returns raw bytes."""
    data = _client().storage.from_(bucket).download(path)
    logger.info("Downloaded from storage: %s/%s (%d bytes)", bucket, path, len(data))
    return data


def create_signed_url(bucket: str, path: str, expires_in: int = 3600) -> str:
    """Mint a time-limited signed URL for a private-bucket object."""
    resp = _client().storage.from_(bucket).create_signed_url(path, expires_in)
    if isinstance(resp, dict):
        for key in ("signedURL", "signedUrl", "signed_url", "url"):
            if resp.get(key):
                return resp[key]
    raise RuntimeError(f"Unexpected signed-url response for {bucket}/{path}: {resp!r}")
