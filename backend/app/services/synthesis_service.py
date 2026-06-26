import json
import logging
import re

from app.config import settings
from app.services import gemma_client

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are an expert Enterprise Document Intelligence assistant. "
    "Answer the user's question using the provided document context, which is "
    "drawn from several specialised stores: plain document text, legal clauses, "
    "research passages, financial tables (shown as markdown), and figures/images "
    "(shown as a caption plus OCR text). Read ALL of the context — the answer may "
    "lie in a table, a clause, or an image's OCR text, not just the plain text. "
    "Synthesise across sources when needed. Cite every source you use with its "
    "numbered reference like [1], [2]. If the context does not contain the answer, "
    "say so plainly instead of guessing. Be accurate, specific, and professional. "
    "FORMATTING RULES FOR THE ANSWER: "
    "1. Make all titles and section headers bold using markdown (e.g. **Title**). "
    "2. Structure the response point by point. Every sentence or distinct point should be its own bullet point using markdown (e.g. - point). "
    "3. Make important facts, metrics, and key takeaways bold using markdown (e.g. **1000 samples**, **Q3 revenue: $5M**). "
    "4. Use only markdown formatting — do NOT use any HTML tags. "
    "5. Ensure the output is highly readable with adequate spacing between sections."
)

_USER_TEMPLATE = """User Query: {query}

Retrieved Context:
{context_blocks}

Write a clear, complete answer to the query grounded in the context above, with
inline citations like [1], [2] pointing at the numbered sources you used.

Return ONLY a JSON object (no markdown fences, no text before or after it):
{{
  "answer": "<detailed answer with inline citations [1], [2], etc.>",
  "confidence": <0.0-1.0 reflecting how well the context answers the query>,
  "sources_used": [<list of citation numbers actually used>],
  "notes": "<brief note about limitations or gaps, or null>"
}}"""


async def synthesize(query: str, chunks: list) -> dict:
    """Generate synthesized answer with citations. Falls back if Gemma unavailable."""
    if not chunks:
        return {
            "answer": (
                "No relevant documents found for your query. "
                "Please try a different search or upload relevant documents first."
            ),
            "confidence": 0.0,
            "sources_used": [],
            "notes": "No matching content found in the knowledge base.",
        }

    context_blocks = _build_context(chunks)

    if not settings.GEMMA4_BASE_URL:
        logger.info("GEMMA4_BASE_URL not set — using fallback synthesis")
        return _fallback(chunks)

    try:
        return await _call_gemma(query, context_blocks)
    except Exception as e:
        logger.warning("Gemma synthesis failed (%s), using fallback", e)
        return _fallback(chunks)


_STORE_LABELS = {
    "vector": "Document",
    "clause": "Legal Clause",
    "research": "Research",
    "table": "Table",
    "image": "Figure/Image",
}


def _build_context(chunks: list) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, 1):
        label = _STORE_LABELS.get(chunk.store_type, "Document")
        meta_parts = [f"Source: {chunk.document_filename or 'unknown'}"]
        if chunk.page_number:
            meta_parts.append(f"Page {chunk.page_number}")
        if chunk.section_title:
            meta_parts.append(f"Section: {chunk.section_title}")
        if chunk.clause_type:
            meta_parts.append(f"Type: {chunk.clause_type}")
        if chunk.risk_level:
            meta_parts.append(f"Risk: {chunk.risk_level}")
        if chunk.source_doi:
            meta_parts.append(f"DOI: {chunk.source_doi}")

        content = _content_for_chunk(chunk)
        blocks.append(f"[{i}] {label} | {' | '.join(meta_parts)}\n{content}")

    return "\n\n---\n\n".join(blocks)


def _content_for_chunk(chunk) -> str:
    """Render the most informative text for a chunk depending on its store.
    Tables → markdown grid; images → caption + OCR; everything else → text."""
    store = chunk.store_type
    if store == "table":
        # Prefer the compact markdown grid; fall back to the summary/raw text.
        return (chunk.table_markdown or chunk.text or "")[:3000]
    if store == "image":
        parts = []
        if getattr(chunk, "caption", None):
            parts.append(f"Caption: {chunk.caption}")
        if getattr(chunk, "ocr_text", None):
            parts.append(f"Text in image: {chunk.ocr_text}")
        return ("\n".join(parts) or chunk.text or "(image)")[:3000]
    # vector / clause / research: allow up to 2000 chars so answers near the
    # boundary are not silently cut off.
    return (chunk.text or "")[:2000]


async def _call_gemma(query: str, context_blocks: str) -> dict:
    user_prompt = _USER_TEMPLATE.format(query=query, context_blocks=context_blocks)
    raw = await gemma_client.chat_async(
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=settings.GEMMA4_MAX_TOKENS,
        temperature=0.1,
    )
    return _parse_answer(raw)


def _parse_answer(raw: str) -> dict:
    """Turn Gemma's reply into the answer dict, tolerating the model's habits.

    The CDAC Gemma endpoint frequently wraps JSON in markdown fences, appends a
    line of commentary after the closing brace (json.loads → 'Extra data'), or
    just answers in plain prose. We try hard to recover a structured answer, and
    when there's no parseable JSON we keep the prose itself as the answer instead
    of throwing it away and dumping raw chunks at the user."""
    obj = _extract_first_json_object(raw)
    if obj and str(obj.get("answer", "")).strip():
        return {
            "answer": _sanitize_html(str(obj["answer"]).strip()),
            "confidence": _safe_float(obj.get("confidence"), 0.7),
            "sources_used": obj.get("sources_used") or [],
            "notes": obj.get("notes"),
        }

    # No usable JSON answer — salvage the prose Gemma actually produced.
    prose = _strip_fences(raw).strip()
    if prose:
        # Pull any [n] citation numbers the model included inline.
        cites = sorted({int(n) for n in re.findall(r"\[(\d+)\]", prose)})
        return {
            "answer": _sanitize_html(prose),
            "confidence": 0.6,
            "sources_used": cites,
            "notes": None,
        }

    # Truly empty response — let the caller fall back to raw chunks.
    raise ValueError("Gemma returned an empty response")


def _strip_fences(text: str) -> str:
    return re.sub(r"```(?:json)?", "", text or "").strip().strip("`").strip()


# HTML tags Gemma sometimes generates despite markdown-only instructions.
# Conversion order matters: convert paired tags first, then strip stragglers.
_HTML_PAIRS = [
    (re.compile(r"<u\s*>(.*?)</u\s*>",           re.IGNORECASE | re.DOTALL), r"**\1**"),
    (re.compile(r"<(?:b|strong)\s*>(.*?)</(?:b|strong)\s*>", re.IGNORECASE | re.DOTALL), r"**\1**"),
    (re.compile(r"<(?:i|em)\s*>(.*?)</(?:i|em)\s*>",         re.IGNORECASE | re.DOTALL), r"*\1*"),
]
_HTML_STRAY_TAG = re.compile(r"</?[a-zA-Z][^<>]{0,60}>")


def _sanitize_html(text: str) -> str:
    """Convert inline HTML tags to markdown equivalents; strip anything else."""
    for pattern, replacement in _HTML_PAIRS:
        text = pattern.sub(replacement, text)
    return _HTML_STRAY_TAG.sub("", text)


def _extract_first_json_object(text: str) -> dict:
    """Parse the first JSON object from an LLM reply, tolerating markdown fences
    and trailing prose after the closing brace (raw_decode reads just the first
    value)."""
    cleaned = _strip_fences(text)
    start = cleaned.find("{")
    if start == -1:
        return {}
    try:
        obj, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        return {}


def _safe_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _fallback(chunks: list) -> dict:
    parts = []
    for i, chunk in enumerate(chunks[:5], 1):
        preview = chunk.text[:400].rstrip()
        parts.append(f"[{i}] From '{chunk.document_filename}' (p.{chunk.page_number or '?'}):\n{preview}…")

    answer = (
        "The following content was retrieved from your documents:\n\n"
        + "\n\n".join(parts)
        + "\n\n_Note: Gemma 4 synthesis is unavailable — showing direct retrieved content._"
    )

    return {
        "answer": answer,
        "confidence": 0.5,
        "sources_used": list(range(1, len(parts) + 1)),
        "notes": "LLM synthesis unavailable. Displaying top retrieved chunks directly.",
    }
