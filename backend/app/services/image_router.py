"""Semantic routing decision for extracted images.

Turns the VLM's free-text store guess + extracted content into an explicit, typed
RoutingDecision. Content-driven, not type-driven:

    real store (table/clause/document/vector)  -> that store
    else, extracted content is searchable       -> vector_store
    else (no meaningful content)                -> image_store (repository)

Key rule: image_store holds ONLY images with no meaningful searchable content
(the pre-filter already skips decorative junk before the VLM ever runs). We do NOT
trust a VLM "image_store" verdict for a content-bearing figure — VLMs routinely call
an informative pie/bar chart a "pure figure" and would orphan it. If the extraction
is searchable, it is routed to a real store so it stays retrievable; if it is genuinely
empty, it stays a repository asset. This never forces empty noise into vector_store
and never orphans informative content.

Pure and dependency-free so it is deterministic, debuggable and unit-testable.
"""
from __future__ import annotations

from dataclasses import dataclass

# Minimum meaningful text length (chars) to consider content genuinely searchable.
# Aligned with the pre-filter's PREFILTER_TEXT_MIN_OCR_CHARS (a real text label).
SEARCHABLE_MIN_CHARS = 12

_REAL_STORES = {"table_store", "clause_store", "document_store", "vector_store"}
_CONTENT_TYPE = {
    "table_store": "table",
    "clause_store": "text",
    "document_store": "text",
    "vector_store": "text",
    "image_store": "figure",
}


def content_type_for(store: str) -> str:
    return _CONTENT_TYPE.get(store, "figure")


def is_searchable(text: str | None) -> bool:
    """True when *text* carries enough real content to be worth indexing."""
    return bool(text and len(text.strip()) >= SEARCHABLE_MIN_CHARS)


@dataclass
class RoutingDecision:
    destination_store: str
    content_type: str
    confidence: float
    reason: str


def decide_route(
    *,
    canonical_store: str,
    structured_content: str,
    ocr_text: str,
    confidence: float = 0.0,
    vlm_succeeded: bool,
    base_reason: str = "",
) -> RoutingDecision:
    """Resolve the final destination store for a KEPT image.

    Args:
        canonical_store: the VLM store guess mapped to a canonical name
                         (``_canonical_store`` output; ``image_store`` for an
                         image/unknown/empty verdict).
        structured_content / ocr_text: the extracted content used to judge whether
                         there is genuinely searchable text.
        vlm_succeeded:   False when the VLM was unavailable / errored / returned no
                         usable decision — then we route purely by content.
    """
    searchable = is_searchable(structured_content) or is_searchable(ocr_text)

    if vlm_succeeded and canonical_store in _REAL_STORES:
        dest = canonical_store
        reason = base_reason or f"VLM routed content to {canonical_store}"
    elif searchable:
        # No specialized store picked (VLM said image/unknown, or failed) but the
        # extraction IS searchable — route it to vector_store so it stays retrievable.
        # We deliberately override a VLM "image_store" verdict here: an informative
        # figure must never be orphaned in the repository-only store.
        dest = "vector_store"
        reason = (f"{base_reason}; " if base_reason else "") + "searchable content routed to vector_store"
    else:
        # Genuinely nothing to search — repository only. (Never forces empty noise
        # into vector_store; never orphans informative content.)
        dest = "image_store"
        reason = base_reason or "no meaningful searchable content; kept as repository asset"

    return RoutingDecision(
        destination_store=dest,
        content_type=content_type_for(dest),
        confidence=float(confidence or 0.0),
        reason=reason,
    )
