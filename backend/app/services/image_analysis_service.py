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


# High-precision, lossless extraction prompt. Objective is INFORMATION
# PRESERVATION (not summarization): extract every visible value, label, tick,
# legend item, axis, symbol and relationship; never estimate when an exact value
# is visible. The model returns the full structured schema below — the lossless
# `caption` drives semantic search, `ocr_text` carries verbatim text, and the
# whole object is persisted to image_store.image_metadata.
EXTRACTION_PROMPT = (
    "You are a high-precision image extraction agent. Objective: INFORMATION "
    "PRESERVATION, not summarization. Extract EVERYTHING visible in this image — "
    "every title, label, legend item, axis label/unit, axis tick, category, "
    "series, exact number, currency symbol, percentage, date, annotation, "
    "footnote and color. Never assume. Never estimate when an exact value is "
    "visible (forbidden words: approximately, around, nearly, close to). Prefer "
    "explicit data labels over axis-scale estimates. Preserve spelling, "
    "capitalization, symbols and punctuation exactly — do not correct OCR.\n\n"
    "Respond with ONLY a single JSON object (no prose before or after) using "
    "EXACTLY this schema:\n"
    '{"image_type":"Bar Chart|Line Chart|Pie Chart|Dashboard|Table|Form|Invoice|'
    'Receipt|Screenshot|Document|Presentation Slide|Diagram|Flowchart|Infographic|'
    'Mixed Content",'
    '"title":"",'
    '"ocr_text":["every line of visible text, verbatim"],'
    '"chart":{"chart_type":"","subtitle":"","legend":[],'
    '"x_axis":{"label":"","values":[]},'
    '"y_axis":{"label":"","unit":"","ticks":[]},'
    '"series":[{"name":"","color":"","points":[{"category":"","value":""}]}]},'
    '"visual_relationships":["e.g. Q1: Actual < Target, difference -1.6 Cr"],'
    '"trends":["only trends supported by visual evidence"],'
    '"caption":"LOSSLESS caption naming the title, chart type, legend items, axis '
    'labels, ALL categories and ALL exact values, plus trends. No vague wording."}\n'
    "Do not skip any axis tick, legend item, category, series or value. If the "
    "image contains no chart, set \"chart\" to null but still fill image_type, "
    "title, ocr_text and a lossless caption. Output ONLY the JSON object."
)


def _ocr_to_text(value) -> str:
    """The schema returns ocr_text as a list of lines; flatten to a string.
    Tolerates a plain string too (older replies)."""
    if isinstance(value, list):
        return "\n".join(str(v).strip() for v in value if str(v).strip())
    return str(value or "").strip()


def _fallback_caption(data: dict, content: str) -> str:
    """Build a non-empty caption when the model omitted the `caption` field, so
    the image still has a meaningful embedding surface."""
    parts: list[str] = []
    if data.get("title"):
        parts.append(str(data["title"]).strip())
    if data.get("image_type"):
        parts.append(f"({str(data['image_type']).strip()})")
    trends = data.get("trends") or []
    if isinstance(trends, list) and trends:
        parts.append(". ".join(str(t).strip() for t in trends[:5]))
    built = " ".join(p for p in parts if p).strip()
    return built or (content[:1000] if content else "")


def describe_image(png_bytes: bytes) -> dict:
    """Lossless extraction of a single cropped image via Gemma-4 vision.

    Returns {caption, ocr_text, metadata}: `caption` is the lossless description
    used for embedding, `ocr_text` the verbatim flattened text, `metadata` the
    full structured extraction (image_type, chart, series, trends...). Non-fatal.
    """
    from app.config import settings

    empty = {"caption": "", "ocr_text": "", "metadata": {}}
    if not settings.GEMMA4_BASE_URL:
        logger.warning("GEMMA4_BASE_URL not set — skipping image description")
        return empty

    b64 = base64.b64encode(png_bytes).decode()
    headers = {"Content-Type": "application/json"}
    if settings.GEMMA4_API_KEY:
        headers["Authorization"] = f"Bearer {settings.GEMMA4_API_KEY}"

    payload = {
        "model": settings.GEMMA4_MODEL_NAME,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": EXTRACTION_PROMPT},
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
        content = resp.json()["choices"][0]["message"]["content"].strip()
        data = _extract_first_json_object(content)

        caption = str(data.get("caption", "")).strip() or _fallback_caption(data, content)
        ocr_text = _ocr_to_text(data.get("ocr_text"))
        return {"caption": caption, "ocr_text": ocr_text, "metadata": data}
    except Exception as exc:
        logger.warning("describe_image failed: %s", exc)
        return empty
