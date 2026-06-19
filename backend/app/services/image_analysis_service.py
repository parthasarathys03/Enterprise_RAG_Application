"""
Render PDF pages that contain embedded images and send them to Gemma 4 vision API.
Returns TextBlocks describing charts, graphs, tables, and KPI data found in images.
"""
import base64
import io
import json
import logging

import httpx

from app.models.document import TextBlock

logger = logging.getLogger(__name__)


def analyze_images(pdf_bytes: bytes, image_page_numbers: list[int], document_id: str) -> list[TextBlock]:
    """Render image pages as PNG, call Gemma vision, return TextBlocks."""
    from app.config import settings

    if not image_page_numbers:
        return []
    if not settings.GEMMA4_BASE_URL:
        logger.warning("[%s] GEMMA4_BASE_URL not set — skipping image analysis", document_id)
        return []

    try:
        import pypdfium2 as pdfium
    except ImportError:
        logger.warning("[%s] pypdfium2 not installed — skipping image analysis", document_id)
        return []

    blocks: list[TextBlock] = []
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        for page_num in image_page_numbers:
            try:
                page = doc[page_num - 1]
                bitmap = page.render(scale=2)
                pil_img = bitmap.to_pil()
                buf = io.BytesIO()
                pil_img.save(buf, format="PNG")
                b64 = base64.b64encode(buf.getvalue()).decode()

                description = _call_gemma_vision(b64, page_num, settings)
                if description:
                    blocks.append(TextBlock(
                        text=description,
                        page_number=page_num,
                        block_type="image_analysis",
                        section_title=f"Image Analysis (Page {page_num})",
                        token_count=len(description.split()),
                    ))
                    logger.info("[%s] Image analysis page %d: %d tokens", document_id, page_num, len(description.split()))
            except Exception as exc:
                logger.warning("[%s] Image analysis failed for page %d: %s", document_id, page_num, exc)
    finally:
        doc.close()

    return blocks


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
        if content.startswith("```"):
            content = content.split("```")[1].lstrip("json").strip()
        data = json.loads(content)
        return {"caption": str(data.get("caption", "")), "ocr_text": str(data.get("ocr_text", ""))}
    except Exception as exc:
        logger.warning("describe_image failed: %s", exc)
        return empty


def _call_gemma_vision(b64_png: str, page_num: int, settings) -> str:
    headers = {"Content-Type": "application/json"}
    if settings.GEMMA4_API_KEY:
        headers["Authorization"] = f"Bearer {settings.GEMMA4_API_KEY}"

    payload = {
        "model": settings.GEMMA4_MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            f"Analyze page {page_num} of this business document. "
                            "Extract and describe all charts, graphs, tables, KPI values, "
                            "figures, and numerical data visible in the image. "
                            "Be specific: include exact numbers, labels, axes, legend entries, "
                            "and any trends shown. Format as structured text."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                    },
                ],
            }
        ],
        "max_tokens": 1024,
        "temperature": 0.1,
    }

    base = settings.GEMMA4_BASE_URL.rstrip("/")
    with httpx.Client(timeout=settings.GEMMA4_TIMEOUT_SECONDS) as client:
        resp = client.post(f"{base}/chat/completions", json=payload, headers=headers)
        resp.raise_for_status()

    return resp.json()["choices"][0]["message"]["content"].strip()
