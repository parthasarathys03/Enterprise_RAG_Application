"""Unit tests for the explicit, content-driven image routing decision.

Pure logic — no VLM/DB. Rule: a real store the VLM picks wins; otherwise the
extraction's searchability decides — searchable -> vector_store, else image_store.
A VLM "image_store" verdict for content-bearing figures is deliberately overridden
(VLMs mislabel informative charts as "pure figures"), but genuinely empty images
stay repository-only.
"""
from app.services.image_router import (
    decide_route, is_searchable, content_type_for, RoutingDecision,
    SEARCHABLE_MIN_CHARS,
)

_SEARCHABLE = "quarterly revenue by region and product line"   # >= threshold
_TINY = "n/a"                                                   # < threshold


def _route(canonical, sc="", ocr="", vlm=True):
    return decide_route(
        canonical_store=canonical,
        structured_content=sc, ocr_text=ocr,
        confidence=0.9, vlm_succeeded=vlm, base_reason="r",
    )


# ── is_searchable / content_type_for ─────────────────────────────────────────

def test_is_searchable_threshold():
    assert is_searchable("x" * SEARCHABLE_MIN_CHARS) is True
    assert is_searchable("x" * (SEARCHABLE_MIN_CHARS - 1)) is False
    assert is_searchable("") is False
    assert is_searchable(None) is False
    assert is_searchable("   " + "x" * SEARCHABLE_MIN_CHARS) is True   # stripped


def test_content_type_for():
    assert content_type_for("table_store") == "table"
    assert content_type_for("vector_store") == "text"
    assert content_type_for("clause_store") == "text"
    assert content_type_for("document_store") == "text"
    assert content_type_for("image_store") == "figure"
    assert content_type_for("weird") == "figure"


# ── real stores win ──────────────────────────────────────────────────────────

def test_real_store_table():
    d = _route("table_store", sc=_SEARCHABLE)
    assert isinstance(d, RoutingDecision)
    assert d.destination_store == "table_store" and d.content_type == "table"
    assert d.confidence == 0.9 and d.reason


def test_real_store_vector_clause_document():
    assert _route("vector_store", sc=_SEARCHABLE).destination_store == "vector_store"
    assert _route("clause_store", sc=_SEARCHABLE).destination_store == "clause_store"
    assert _route("document_store", sc=_SEARCHABLE).destination_store == "document_store"


# ── image/unknown verdict -> content decides ─────────────────────────────────

def test_image_verdict_with_searchable_content_overridden_to_vector():
    # VLM said image_store but the figure has real content -> vector_store (not orphaned).
    d = _route("image_store", sc=_SEARCHABLE)
    assert d.destination_store == "vector_store" and d.content_type == "text"


def test_image_verdict_with_searchable_ocr_only_to_vector():
    assert _route("image_store", sc="", ocr=_SEARCHABLE).destination_store == "vector_store"


def test_image_verdict_without_content_stays_image():
    d = _route("image_store", sc=_TINY, ocr=_TINY)
    assert d.destination_store == "image_store" and d.content_type == "figure"


def test_image_verdict_empty_stays_image():
    assert _route("image_store", sc="", ocr="").destination_store == "image_store"


# ── no valid VLM decision (failed / unavailable) ─────────────────────────────

def test_vlm_failed_searchable_ocr_to_vector():
    assert _route("image_store", sc="", ocr=_SEARCHABLE, vlm=False).destination_store == "vector_store"


def test_vlm_failed_no_text_stays_image():
    assert _route("image_store", sc="", ocr="", vlm=False).destination_store == "image_store"


def test_vlm_failed_ignores_stale_store_name():
    # a failed VLM routes purely by content even if a store name is present
    assert _route("table_store", sc="", ocr="", vlm=False).destination_store == "image_store"
