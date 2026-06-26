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


def _repair_json_newlines(text: str) -> str:
    """Replace literal newlines/tabs inside JSON string values with their escape
    sequences. LLMs often emit actual control characters inside strings, which
    makes the JSON technically invalid and trips json.loads()."""
    result = []
    in_string = False
    escape_next = False
    for ch in text:
        if escape_next:
            result.append(ch)
            escape_next = False
        elif ch == "\\":
            result.append(ch)
            escape_next = True
        elif ch == '"':
            in_string = not in_string
            result.append(ch)
        elif in_string and ch == "\n":
            result.append("\\n")
        elif in_string and ch == "\r":
            result.append("\\r")
        elif in_string and ch == "\t":
            result.append("\\t")
        else:
            result.append(ch)
    return "".join(result)


def _extract_first_json_object(text: str) -> dict:
    """Parse the first JSON object out of an LLM reply, tolerating:
    - markdown fences (```json … ```)
    - trailing prose after the closing brace
    - literal newlines inside string values (common Gemma habit)
    """
    # Strip ALL variants of code fences (```json, ```, ~~~) then stray backticks
    cleaned = re.sub(r"```(?:json|JSON)?|~~~", "", text or "")
    cleaned = cleaned.strip().strip("`").strip()
    start = cleaned.find("{")
    if start == -1:
        return {}
    json_str = cleaned[start:]
    # Pass 1: try as-is
    try:
        obj, _ = json.JSONDecoder().raw_decode(json_str)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        pass
    # Pass 2: repair literal control characters inside string values
    try:
        repaired = _repair_json_newlines(json_str)
        obj, _ = json.JSONDecoder().raw_decode(repaired)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


_VALID_CONTENT_TYPES = {"figure", "table", "text"}


def describe_image(png_bytes: bytes) -> dict:
    """Caption + OCR + content-type classification for a single cropped image.

    Returns:
        caption      – factual description of the image
        ocr_text     – verbatim text extracted from the image
        content_type – 'table' | 'text' | 'figure'
    """
    from app.config import settings

    empty = {"caption": "", "ocr_text": "", "content_type": "figure"}
    if not settings.GEMMA4_BASE_URL:
        logger.warning("GEMMA4_BASE_URL not set — skipping image description")
        return empty

    b64 = base64.b64encode(png_bytes).decode()
    headers = {"Content-Type": "application/json"}
    if settings.GEMMA4_API_KEY:
        headers["Authorization"] = f"Bearer {settings.GEMMA4_API_KEY}"

    prompt = (
        "You are analyzing one image cropped from a business or technical document. "
        'Respond with ONLY a JSON object — no markdown fences, no extra text: '
        '{"caption": "...", "ocr_text": "...", "content_type": "..."}. '
        "caption = a precise factual description including chart type, axes, legend, "
        "series, KPIs and any exact numbers/trends visible. "
        "ocr_text = all text visible in the image verbatim (empty string if none). "
        "content_type = classify as exactly one of: "
        "'table' if the image is primarily a data table or grid with rows and columns; "
        "'text' if the image is primarily readable text, paragraphs, lists, or headings; "
        "'figure' for charts, graphs, diagrams, photos, or anything else."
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
        "max_tokens": 4096,
        "temperature": 0.0,
    }

    base = settings.GEMMA4_BASE_URL.rstrip("/")
    try:
        with httpx.Client(timeout=settings.GEMMA4_TIMEOUT_SECONDS) as client:
            resp = client.post(f"{base}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()
        raw_resp = resp.json()
        content = raw_resp["choices"][0]["message"]["content"].strip()
        logger.debug("describe_image raw response (first 300): %s", content[:300])
        data = _extract_first_json_object(content)
        caption = str(data.get("caption", "")).strip()
        ocr_text = str(data.get("ocr_text", "")).strip()
        if not caption and not ocr_text:
            # JSON parse failed — store the plain text response, fences stripped
            fallback = re.sub(r"```(?:json|JSON)?|~~~|`", "", content).strip()
            caption = fallback[:500]
            logger.warning("describe_image: JSON parse failed, storing raw text as caption. "
                           "Raw (first 200): %r", content[:200])
        raw_ct = str(data.get("content_type", "figure")).strip().lower()
        content_type = raw_ct if raw_ct in _VALID_CONTENT_TYPES else "figure"
        return {"caption": caption, "ocr_text": ocr_text, "content_type": content_type}
    except Exception as exc:
        logger.warning("describe_image failed (%s: %s)", type(exc).__name__, exc)
        return empty
