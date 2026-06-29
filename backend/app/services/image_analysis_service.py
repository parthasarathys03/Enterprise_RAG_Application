"""
Per-image vision analysis: extract structured knowledge from a cropped document image
via the Gemma 4 multimodal API (OpenAI-compatible /chat/completions). Used by the
ingestion images stage. Combines the raw image with raw OCR text to produce a
retrieval-ready structured extraction and a routing decision (detected_store).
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


def _canonical_store(raw: str) -> str:
    """Map VLM free-text store name to a canonical snake_case store identifier."""
    lower = raw.lower()
    if "table" in lower:
        return "table_store"
    if "clause" in lower:
        return "clause_store"
    if "normal" in lower or "chunk" in lower or "text" in lower:
        return "vector_store"
    if "image" in lower:
        return "image_store"
    return "image_store"


def _content_type_from_store(store: str) -> str:
    """Derive a content_type string from a canonical store name."""
    mapping = {
        "table_store": "table",
        "vector_store": "text",
        "clause_store": "text",
        "image_store": "figure",
    }
    return mapping.get(store, "figure")


_VLM_PROMPT = (
    "You are an expert multimodal document understanding model responsible for extracting "
    "knowledge from document images for a Retrieval-Augmented Generation (RAG) system.\n"
    "Your primary objective is NOT to summarize the image. Your responsibility is to extract "
    "every meaningful piece of information as accurately and completely as possible because "
    "future semantic search, retrieval, and question answering will depend entirely on this "
    "extracted knowledge.\n"
    "You will receive:\n"
    "- The original image.\n"
    "- The raw OCR output.\n"
    "Treat the OCR output only as supporting evidence. It may contain OCR mistakes, incorrect "
    "ordering, missing words, formatting issues, or recognition errors.\n"
    "Carefully compare the OCR text with the image and use both sources together to reconstruct "
    "the most accurate understanding of the document.\n"
    "Deeply analyze the image and preserve every meaningful detail, including but not limited to: "
    "Titles, Headings, Paragraphs, Lists, Tables, Table structure, Key-value pairs, Figure labels, "
    "Diagram relationships, Charts, Mathematical expressions, Symbols, Units, Measurements, Dates, "
    "Entities, Relationships, Captions, Annotations, Domain-specific information, and any semantic "
    "information useful for future retrieval.\n"
    "If OCR misses information that is visible in the image, recover it from the image.\n"
    "If OCR contains mistakes, use the image to understand the correct meaning while leaving the "
    "raw OCR unchanged in storage.\n"
    "Do NOT generate only a caption or short summary.\n"
    "Generate a rich structured extraction that preserves the complete meaning of the image and "
    "contains sufficient information for future RAG retrieval without needing to process the "
    "original image again.\n"
    "After understanding the content, determine the single most appropriate destination store.\n"
    "Possible stores include: Normal Chunk Store, Table Store, Clause Store, Image Store.\n"
    "The destination should be selected based on the extracted content, not merely the image type.\n"
    "Respond with ONLY a JSON object — no markdown fences, no extra text — with exactly these keys:\n"
    '{"detected_store": "...", "structured_content": "...", "ocr_text": "...", "confidence": 0.0, '
    '"reason_for_store_selection": "..."}\n'
    'detected_store = one of exactly: "Normal Chunk Store", "Table Store", "Clause Store", '
    '"Image Store".\n'
    "structured_content = the complete, retrieval-ready structured extraction (rich text). It must "
    "NOT be a short caption or summary. It should already follow the schema/shape expected by the "
    "detected destination store so it can be stored with minimal post-processing.\n"
    "ocr_text = ALL text visible in the image, transcribed verbatim by you reading the image "
    "directly. Use the raw OCR only to help disambiguate hard-to-read characters; this is your own "
    "corrected, complete transcription of the visible text (empty string if the image has no text).\n"
    "confidence = a number between 0 and 1 for your store selection.\n"
    "reason_for_store_selection = a brief justification."
)


def analyze_image(png_bytes: bytes, raw_ocr_text: str) -> dict:
    """Extract structured knowledge from a cropped document image for RAG ingestion.

    Sends both the image and the raw OCR text to the Gemma 4 multimodal VLM. The VLM
    performs a rich, retrieval-ready extraction and determines the appropriate destination
    store. The raw OCR is included as supporting evidence so the model can reconcile OCR
    errors against what it sees in the image.

    Args:
        png_bytes:    PNG image bytes of the cropped document region.
        raw_ocr_text: Raw OCR text already extracted from the same region (may be empty).

    Returns:
        A dict with keys:
            structured_content       – rich extraction text (never empty if VLM succeeded)
            vlm_ocr_text             – VLM's own verbatim transcription of the image text
            detected_store           – canonical store name (snake_case)
            confidence               – float in [0, 1]
            reason_for_store_selection – brief justification string
            content_type             – derived from detected_store
    """
    from app.config import settings

    _fallback = {
        "structured_content": raw_ocr_text or "",
        "vlm_ocr_text": "",
        "detected_store": "image_store",
        "confidence": 0.0,
        "reason_for_store_selection": "VLM unavailable; defaulted to image_store",
        "content_type": "figure",
    }

    if not settings.GEMMA4_BASE_URL:
        logger.warning("GEMMA4_BASE_URL not set — skipping image analysis")
        return _fallback

    try:
        b64 = base64.b64encode(png_bytes).decode()
        headers = {"Content-Type": "application/json"}
        if settings.GEMMA4_API_KEY:
            headers["Authorization"] = f"Bearer {settings.GEMMA4_API_KEY}"

        ocr_section = (
            "\n\n--- RAW OCR OUTPUT (supporting evidence, may contain errors) ---\n"
            + (raw_ocr_text or "")
        )
        full_prompt = _VLM_PROMPT + ocr_section

        payload = {
            "model": settings.GEMMA4_MODEL_NAME,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": full_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            }],
            "max_tokens": 4096,
            "temperature": 0.0,
        }

        base = settings.GEMMA4_BASE_URL.rstrip("/")
        with httpx.Client(timeout=settings.GEMMA4_TIMEOUT_SECONDS) as client:
            resp = client.post(f"{base}/chat/completions", json=payload, headers=headers)
            resp.raise_for_status()

        raw_resp = resp.json()
        content = raw_resp["choices"][0]["message"]["content"].strip()
        logger.debug("analyze_image raw response (first 300): %s", content[:300])

        data = _extract_first_json_object(content)

        # --- structured_content ---
        raw_sc = data.get("structured_content", "")
        if isinstance(raw_sc, (dict, list)):
            structured_content = json.dumps(raw_sc, ensure_ascii=False, indent=2)
        else:
            structured_content = str(raw_sc).strip()

        if not structured_content:
            # JSON parse failed entirely — fall back to stripped raw response text
            structured_content = re.sub(r"```(?:json|JSON)?|~~~|`", "", content).strip()
            logger.warning(
                "analyze_image: structured_content empty after JSON parse; "
                "storing raw VLM text. Raw (first 200): %r",
                content[:200],
            )

        # --- vlm_ocr_text (VLM's own verbatim transcription, distinct from raw OCR) ---
        raw_vlm_ocr = data.get("ocr_text", "")
        if isinstance(raw_vlm_ocr, (dict, list)):
            vlm_ocr_text = json.dumps(raw_vlm_ocr, ensure_ascii=False)
        else:
            vlm_ocr_text = str(raw_vlm_ocr).strip()

        # --- detected_store ---
        raw_store = str(data.get("detected_store", "")).strip()
        detected_store = _canonical_store(raw_store) if raw_store else "image_store"

        # --- confidence ---
        try:
            confidence = float(data.get("confidence", 0.0))
            confidence = max(0.0, min(1.0, confidence))
        except (TypeError, ValueError):
            confidence = 0.0

        # --- reason_for_store_selection ---
        reason = str(data.get("reason_for_store_selection", "")).strip()

        return {
            "structured_content": structured_content,
            "vlm_ocr_text": vlm_ocr_text,
            "detected_store": detected_store,
            "confidence": confidence,
            "reason_for_store_selection": reason,
            "content_type": _content_type_from_store(detected_store),
        }

    except Exception as exc:
        logger.warning("analyze_image failed (%s: %s)", type(exc).__name__, exc)
        return _fallback
