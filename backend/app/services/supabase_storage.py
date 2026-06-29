import logging
import time

from supabase import create_client

logger = logging.getLogger(__name__)

_UPLOAD_MAX_ATTEMPTS = 4


def _client():
    from app.config import settings
    return create_client(settings.SUPABASE_URL, settings.SUPABASE_SERVICE_KEY)


def upload_file(bucket: str, path: str, content: bytes, content_type: str = "application/pdf") -> str:
    """Upload bytes to Supabase Storage. Returns the storage path.

    Uses upsert so re-ingestion / reprocessing of the same document_id (which
    yields deterministic paths like images/<doc_id>/<idx>.png) overwrites the
    existing object instead of failing with a 409 "already exists".

    Retries on transient failures. The storage3 SDK has a latent bug: a network
    hiccup during the request (httpx ConnectError/ReadTimeout — both subclasses
    of HTTPError) lands in its `except HTTPError` branch, which references an
    unassigned `response` and raises `UnboundLocalError: ... 'response' ...`,
    masking the real transient error. Under rapid sequential uploads (per-image
    and per-table-crop) this intermittently dropped objects, leaving NULL
    storage paths. A fresh retry re-issues the request and almost always
    succeeds, so we retry with linear backoff before giving up."""
    last_exc: Exception | None = None
    for attempt in range(1, _UPLOAD_MAX_ATTEMPTS + 1):
        try:
            _client().storage.from_(bucket).upload(
                path=path,
                file=content,
                file_options={"content-type": content_type, "upsert": "true"},
            )
            logger.info("Uploaded to storage: %s/%s", bucket, path)
            return path
        except Exception as exc:  # incl. the SDK's UnboundLocalError on a transient HTTPError
            last_exc = exc
            if attempt < _UPLOAD_MAX_ATTEMPTS:
                logger.warning(
                    "upload %s/%s failed (attempt %d/%d): %s — retrying",
                    bucket, path, attempt, _UPLOAD_MAX_ATTEMPTS, exc,
                )
                time.sleep(0.5 * attempt)
    raise RuntimeError(f"upload failed after {_UPLOAD_MAX_ATTEMPTS} attempts: {bucket}/{path}") from last_exc


def download_file(bucket: str, path: str) -> bytes:
    """Download a file from Supabase Storage. Returns raw bytes."""
    data = _client().storage.from_(bucket).download(path)
    logger.info("Downloaded from storage: %s/%s (%d bytes)", bucket, path, len(data))
    return data


def delete_files(bucket: str, paths: list[str]) -> None:
    """Delete a list of files from a Supabase Storage bucket.

    Missing paths are silently ignored by the storage API, so this is safe to
    call even when some files were never uploaded or were already deleted.
    """
    if not paths:
        return
    _client().storage.from_(bucket).remove(paths)
    logger.info("Deleted %d file(s) from storage bucket %s", len(paths), bucket)


def create_signed_url(bucket: str, path: str, expires_in: int = 3600) -> str:
    """Mint a time-limited signed URL for a private-bucket object."""
    resp = _client().storage.from_(bucket).create_signed_url(path, expires_in)
    if isinstance(resp, dict):
        for key in ("signedURL", "signedUrl", "signed_url", "url"):
            if resp.get(key):
                return resp[key]
    raise RuntimeError(f"Unexpected signed-url response for {bucket}/{path}: {resp!r}")
