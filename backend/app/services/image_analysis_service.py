"""
Per-image vision analysis: caption + OCR a single cropped image (figure/chart)
via the Gemma 4 vision API. Used by the ingestion images stage.
"""
import base64
import json
import logging
import re

import httpx

logger = logging.getLogger(__name__)


def _extract_first_json_object(text: str) -> dict:
    """Parse the first JSON object out of an LLM reply, tolerating markdown
    fences and any prose/extra data after the closing brace. Gemma frequently
    appends a second line of commentary which makes a plain json.loads() raise
    'Extra data: line 2 column 1' — raw_decode() reads just the first value."""
    cleaned = re.sub(r"```(?:json)?", "", text or "").strip().strip("`").strip()
    start = cleaned.find("{")
    if start == -1:
        return {}
    try:
        obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def describe_image(png_bytes: bytes) -> dict:
    """Caption + OCR a single cropped image via Gemma-4 vision. Non-fatal."""
    from app.config import settings

    empty = {"caption": "", "ocr_text": ""}
    if not settings.GEMMA4_BASE_URL:
        logger.warning("GEMMA4_BASE_URL not set — skipping image description")
        return empty

    b64 = base64.b64encode(png_bytes).decode()
    headers = {"Content-Type": "application/json"}
    if settings.GEMMA4_API_KEY:
        headers["Authorization"] = f"Bearer {settings.GEMMA4_API_KEY}"

    prompt = (
        "You are analyzing one figure/chart/image cropped from a business or "
        "technical document. Respond with ONLY a JSON object: "
        '{"caption": "...", "ocr_text": "..."}. '
        "caption = a precise factual description including chart type, axes, "
        "legend, series, KPIs and any exact numbers/trends. "
        "ocr_text = all text visible in the image, verbatim (empty string if none)."
    )
    payload = {
        "model": settings.GEMMA4_MODEL_NAME,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
        "max_tokens": 1024,
        "temperature": 0.1,
    }

    base = settings.GEMMA4_BASE_URL.rstrip("/")
    try:
        with httpx.Client(timeout=settings.GEMMA4_TIMEOUT_SECONDS) as client:
            resp = client.post(f"{base}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"].strip()
        data = _extract_first_json_object(content)
        caption = str(data.get("caption", "")).strip()
        ocr_text = str(data.get("ocr_text", "")).strip()
        if not caption and not ocr_text:
            # JSON missing/unparseable but we still got text back — keep it as the
            # caption rather than dropping the vision result entirely.
            caption = content[:1000]
        return {"caption": caption, "ocr_text": ocr_text}
    except Exception as exc:
        logger.warning("describe_image failed: %s", exc)
        return empty
