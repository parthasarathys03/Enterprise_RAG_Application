"""
Shared Gemma 4 (CDAC OpenAI-compatible) chat client.

Centralises every chat-completions call so callers get:
  - a pooled, reused HTTP connection (no per-call TLS handshake)
  - fast retries on transient failures (connect errors, 429/5xx gateway overload)
  - a short connect timeout (fail fast on a dead endpoint) separate from the long
    read timeout (the model genuinely needs time to generate)

The CDAC endpoint is sometimes slow or returns 502/503/504 under load. Previously
each service built its own one-shot httpx.Client and a single transient failure
immediately degraded the request (raw-chunk fallback / search-all). Retrying the
transient ones recovers most of those cases without paying the full read timeout.
"""
import logging
import time

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

# Transient, typically-immediate server-side failures worth retrying.
_RETRYABLE_STATUS = {429, 500, 502, 503, 504}

_client: httpx.Client | None = None


def _get_client() -> httpx.Client:
    """Lazily build a process-wide pooled client. Reused across all calls so the
    TLS handshake to the CDAC endpoint is paid once, not per request."""
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.Client(
            timeout=httpx.Timeout(
                connect=settings.GEMMA4_CONNECT_TIMEOUT_SECONDS,
                read=settings.GEMMA4_TIMEOUT_SECONDS,
                write=settings.GEMMA4_CONNECT_TIMEOUT_SECONDS,
                pool=settings.GEMMA4_CONNECT_TIMEOUT_SECONDS,
            ),
            limits=httpx.Limits(
                max_keepalive_connections=10,
                max_connections=20,
                keepalive_expiry=60,
            ),
        )
    return _client


def _backoff(attempt: int) -> float:
    # 0.5s, 1.0s, 2.0s … capped at 4s.
    return min(0.5 * (2 ** (attempt - 1)), 4.0)


def chat(
    messages: list[dict],
    max_tokens: int,
    temperature: float = 0.1,
    retries: int | None = None,
) -> str:
    """Call the Gemma chat-completions endpoint and return the message content.

    Retries transient connect errors and 429/5xx responses with short backoff.
    Does NOT retry read timeouts (the model is already generating — retrying just
    piles on load). Raises on final failure so the caller decides how to degrade.
    """
    if not settings.GEMMA4_BASE_URL:
        raise RuntimeError("GEMMA4_BASE_URL not configured")

    attempts = (settings.GEMMA4_MAX_RETRIES if retries is None else retries) + 1
    url = f"{settings.GEMMA4_BASE_URL.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if settings.GEMMA4_API_KEY:
        headers["Authorization"] = f"Bearer {settings.GEMMA4_API_KEY}"
    payload = {
        "model": settings.GEMMA4_MODEL_NAME,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }

    client = _get_client()
    last_exc: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            resp = client.post(url, json=payload, headers=headers)
            if resp.status_code in _RETRYABLE_STATUS and attempt < attempts:
                logger.warning(
                    "Gemma %s (attempt %d/%d) — retrying", resp.status_code, attempt, attempts
                )
                time.sleep(_backoff(attempt))
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"].strip()
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:
            last_exc = exc
            logger.warning("Gemma connect error (attempt %d/%d): %s", attempt, attempts, exc)
            if attempt < attempts:
                time.sleep(_backoff(attempt))
                continue
            raise
        except httpx.ReadTimeout:
            # Model is generating but exceeded the read timeout — retrying would
            # only add load. Surface it so the caller can degrade immediately.
            logger.warning("Gemma read timeout after %ds", settings.GEMMA4_TIMEOUT_SECONDS)
            raise

    if last_exc:
        raise last_exc
    raise RuntimeError("Gemma call failed after retries")
