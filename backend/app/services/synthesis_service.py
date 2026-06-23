import json
import logging

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are an expert Enterprise Document Intelligence assistant. "
    "Answer queries using ONLY the provided document context. "
    "Always cite sources using numbered references [1], [2], etc. "
    "Be accurate, concise, and professional. "
    "FORMATTING RULES FOR THE ANSWER: "
    "1. Make all titles and section headers bold (e.g. **Title**). "
    "2. Structure the response point by point based on full stops. Every sentence or distinct point should be its own bullet point. "
    "3. Use HTML <u> tags (e.g. <u>important detail</u>) to underline important facts, metrics, or key takeaways. "
    "4. Ensure the output is highly readable, using adequate spacing."
)

_USER_TEMPLATE = """User Query: {query}

Retrieved Context:
{context_blocks}

Respond with JSON only (no markdown fences):
{{
  "answer": "<detailed answer with inline citations [1], [2], etc.>",
  "confidence": <0.0-1.0 reflecting how well the context answers the query>,
  "sources_used": [<list of citation numbers actually used>],
  "notes": "<brief note about limitations or gaps, or null>"
}}"""


def synthesize(query: str, chunks: list) -> dict:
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
        return _call_gemma(query, context_blocks)
    except Exception as e:
        logger.warning("Gemma synthesis failed (%s), using fallback", e)
        return _fallback(chunks)


def _build_context(chunks: list) -> str:
    store_labels = {
        "vector": "Document",
        "clause": "Legal Clause",
        "research": "Research",
        "table": "Table",
    }
    blocks = []
    for i, chunk in enumerate(chunks, 1):
        label = store_labels.get(chunk.store_type, "Document")
        meta_parts = [f"Source: {chunk.document_filename}"]
        if chunk.page_number:
            meta_parts.append(f"Page {chunk.page_number}")
        if chunk.clause_type:
            meta_parts.append(f"Type: {chunk.clause_type}")
        if chunk.risk_level:
            meta_parts.append(f"Risk: {chunk.risk_level}")
        if chunk.source_doi:
            meta_parts.append(f"DOI: {chunk.source_doi}")

        # For table chunks prefer the compact markdown over potentially-huge raw_text.
        # For other chunk types use up to 2000 chars so answers near the 1000-char
        # boundary are not silently cut off.
        if chunk.store_type == "table" and chunk.table_markdown:
            content = chunk.table_markdown
        else:
            content = chunk.text[:2000]

        blocks.append(f"[{i}] {label} | {' | '.join(meta_parts)}\n{content}")

    return "\n\n---\n\n".join(blocks)


def _call_gemma(query: str, context_blocks: str) -> dict:
    user_prompt = _USER_TEMPLATE.format(query=query, context_blocks=context_blocks)

    headers = {"Content-Type": "application/json"}
    if settings.GEMMA4_API_KEY:
        headers["Authorization"] = f"Bearer {settings.GEMMA4_API_KEY}"

    payload = {
        "model": settings.GEMMA4_MODEL_NAME,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": settings.GEMMA4_MAX_TOKENS,
        "temperature": 0.1,
    }

    base = settings.GEMMA4_BASE_URL.rstrip("/")
    with httpx.Client(timeout=settings.GEMMA4_TIMEOUT_SECONDS) as client:
        resp = client.post(
            f"{base}/chat/completions",
            json=payload,
            headers=headers,
        )
        resp.raise_for_status()

    raw = resp.json()["choices"][0]["message"]["content"].strip()

    # Strip markdown fences if present
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) >= 2 else raw
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    parsed = json.loads(raw)
    return {
        "answer": str(parsed.get("answer", "")),
        "confidence": float(parsed.get("confidence", 0.7)),
        "sources_used": parsed.get("sources_used", []),
        "notes": parsed.get("notes"),
    }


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
