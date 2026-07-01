import json
import logging
import re

from app.config import settings
from app.services import gemma_client

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a document intelligence assistant. "
    "Answer using only the provided context. Cite sources as [1], [2]. "
    "Use markdown: **bold** key facts, - bullet points. Be concise."
)

_USER_TEMPLATE = """User Query: {query}

Retrieved Context:
{context_blocks}

Write a clear, complete answer to the query grounded in the context above, with
inline citations like [1], [2] pointing at the numbered sources you used.

Return ONLY a JSON object (no markdown fences, no text before or after it):
{{
  "answer": "<detailed answer with inline citations [1], [2], etc.>",
  "confidence": <A number 0.0-1.0. Use 0.85-1.0 when the context directly and completely answers the query. Use 0.65-0.84 when the answer is mostly covered but some details are inferred. Use 0.40-0.64 when only partial information is available. Use below 0.40 when the context is largely irrelevant.>,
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
    ret_conf = retrieval_confidence(chunks)

    if not settings.GEMMA4_BASE_URL:
        logger.info("GEMMA4_BASE_URL not set — using fallback synthesis")
        return _fallback(chunks, ret_conf)

    try:
        return await _call_gemma(query, context_blocks, retrieval_confidence=ret_conf)
    except Exception as e:
        logger.warning("Gemma synthesis failed (%s), using fallback", e)
        return _fallback(chunks, ret_conf)


_STORE_LABELS = {
    "vector": "Document",
    "clause": "Legal Clause",
    "research": "Research",
    "table": "Table",
    "image": "Figure/Image",
}


_BLOCK_SEP = "\n\n---\n\n"


def _build_context(chunks: list) -> str:
    """Assemble numbered context blocks, highest-ranked chunk first, while
    keeping the TOTAL assembled context under settings.SYNTHESIS_CONTEXT_MAX_CHARS.

    Per-chunk truncation (see _content_for_chunk) already bounds each block, but
    with enough retrieved chunks the sum can still overflow the Gemma context
    window. Blocks are accumulated in order; once the next block would push the
    running total over budget, it is trimmed to fit (if any room remains) or
    dropped entirely, and accumulation stops. Because chunks arrive pre-sorted
    by relevance, the budget always keeps the best-ranked chunks."""
    budget = settings.SYNTHESIS_CONTEXT_MAX_CHARS

    blocks = []
    total_len = 0
    dropped = 0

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
        block = f"[{i}] {label} | {' | '.join(meta_parts)}\n{content}"

        sep_len = len(_BLOCK_SEP) if blocks else 0
        remaining = budget - total_len - sep_len

        if remaining <= 0:
            dropped += len(chunks) - i + 1
            logger.info(
                "synthesis context budget (%d chars) reached — dropping %d remaining chunk(s)",
                budget, dropped,
            )
            break

        if len(block) > remaining:
            # Trim this block to fit exactly, then stop — it's the last one.
            block = block[:remaining]
            blocks.append(block)
            total_len += sep_len + len(block)
            dropped = len(chunks) - i
            logger.info(
                "synthesis context budget (%d chars) reached — trimmed chunk %d and "
                "dropped %d remaining chunk(s)",
                budget, i, dropped,
            )
            break

        blocks.append(block)
        total_len += sep_len + len(block)

    return _BLOCK_SEP.join(blocks)


def _content_for_chunk(chunk) -> str:
    """Render the most informative text for a chunk depending on its store.
    Tables → markdown grid; images → caption + OCR; everything else → text."""
    store = chunk.store_type
    if store == "table":
        return (chunk.table_markdown or chunk.text or "")[:1000]
    if store == "image":
        parts = []
        if getattr(chunk, "caption", None):
            parts.append(f"Caption: {chunk.caption}")
        if getattr(chunk, "ocr_text", None):
            parts.append(f"Text in image: {chunk.ocr_text}")
        return ("\n".join(parts) or chunk.text or "(image)")[:1000]
    return (chunk.text or "")[:600]


async def _call_gemma(query: str, context_blocks: str, retrieval_confidence: float = 0.0) -> dict:
    user_prompt = _USER_TEMPLATE.format(query=query, context_blocks=context_blocks)
    raw = await gemma_client.chat_async(
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        max_tokens=settings.GEMMA4_MAX_TOKENS,
        temperature=0.1,
    )
    return _parse_answer(raw, retrieval_confidence=retrieval_confidence)


def _parse_answer(raw: str, retrieval_confidence: float = 0.0) -> dict:
    """Turn Gemma's reply into the answer dict, tolerating the model's habits.

    The CDAC Gemma endpoint frequently wraps JSON in markdown fences, appends a
    line of commentary after the closing brace (json.loads → 'Extra data'), or
    just answers in plain prose. We try hard to recover a structured answer, and
    when there's no parseable JSON we keep the prose itself as the answer instead
    of throwing it away and dumping raw chunks at the user.

    Blends the LLM's self-rated confidence with the retrieval signal so that a
    correct answer backed by high-scoring retrieved chunks always scores well,
    regardless of LLM conservatism."""
    obj = _extract_first_json_object(raw)
    if obj and str(obj.get("answer", "")).strip():
        llm_conf = _safe_float(obj.get("confidence"), retrieval_confidence)
        blended = _blend_confidence(llm_conf, retrieval_confidence)
        return {
            "answer": _sanitize_html(str(obj["answer"]).strip()),
            "confidence": blended,
            "sources_used": obj.get("sources_used") or [],
            "notes": obj.get("notes"),
        }

    # No usable JSON answer — salvage the prose Gemma actually produced.
    prose = _strip_fences(raw).strip()
    if prose:
        # Pull any [n] citation numbers the model included inline.
        cites = sorted({int(n) for n in re.findall(r"\[(\d+)\]", prose)})
        blended = _blend_confidence(0.65, retrieval_confidence)
        return {
            "answer": _sanitize_html(prose),
            "confidence": blended,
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


def retrieval_confidence(chunks: list) -> float:
    """Derive a 0-1 confidence from the reranker relevance scores of the top chunks.

    Strategy: take the MAX relevance score (the best-matching chunk drives trust),
    then blend with the mean of the top-3 to avoid a single fluke chunk inflating
    the score. Clamp to [0, 1]."""
    if not chunks:
        return 0.0
    scores = sorted(
        (getattr(c, "relevance_score", 0.0) for c in chunks),
        reverse=True,
    )
    top_score = scores[0]
    top3_mean = sum(scores[:3]) / min(len(scores), 3)
    # 60 % weight on best chunk, 40 % on top-3 mean
    raw = 0.6 * top_score + 0.4 * top3_mean
    return round(min(max(raw, 0.0), 1.0), 4)


def _blend_confidence(llm_conf: float, retrieval_conf: float) -> float:
    """Blend LLM self-rated confidence (40 %) with retrieval signal (60 %).

    The retrieval signal is more objective (reranker CrossEncoder scores) so we
    weight it higher. Both values are clamped to [0, 1] before blending."""
    llm = min(max(llm_conf, 0.0), 1.0)
    ret = min(max(retrieval_conf, 0.0), 1.0)
    blended = 0.4 * llm + 0.6 * ret
    return round(min(max(blended, 0.0), 1.0), 4)


_STREAM_USER_TEMPLATE = """Query: {query}

Context:
{context_blocks}

Answer with citations [1], [2]. Use markdown."""


async def synthesize_stream(query: str, chunks: list):
    """Stream answer tokens. Yields raw text deltas; no JSON envelope.
    Falls back to yielding the full fallback text on error."""
    if not chunks:
        yield (
            "No relevant documents found for your query. "
            "Please try a different search or upload relevant documents first."
        )
        return

    context_blocks = _build_context(chunks)

    if not settings.GEMMA4_BASE_URL:
        yield _fallback(chunks)["answer"]
        return

    user_prompt = _STREAM_USER_TEMPLATE.format(query=query, context_blocks=context_blocks)
    try:
        async for token in gemma_client.chat_async_stream(
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=settings.GEMMA4_MAX_TOKENS,
            temperature=0.1,
        ):
            yield token
    except Exception as e:
        logger.warning("Gemma stream failed (%s) — yielding fallback", e)
        yield _fallback(chunks)["answer"]


def _fallback(chunks: list, ret_conf: float = 0.0) -> dict:
    parts = []
    for i, chunk in enumerate(chunks[:5], 1):
        preview = chunk.text[:400].rstrip()
        parts.append(f"[{i}] From '{chunk.document_filename}' (p.{chunk.page_number or '?'}):\n{preview}…")

    answer = (
        "The following content was retrieved from your documents:\n\n"
        + "\n\n".join(parts)
        + "\n\n_Note: Gemma 4 synthesis is unavailable — showing direct retrieved content._"
    )

    # Use retrieval confidence directly in fallback (no LLM to blend with)
    conf = round(min(max(ret_conf, 0.5), 1.0), 4) if ret_conf > 0 else 0.5
    return {
        "answer": answer,
        "confidence": conf,
        "sources_used": list(range(1, len(parts) + 1)),
        "notes": "LLM synthesis unavailable. Displaying top retrieved chunks directly.",
    }
