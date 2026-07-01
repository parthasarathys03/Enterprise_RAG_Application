from unittest.mock import patch
import app.services.intent_service as intent


def test_rule_based_legal_query():
    out = intent._rule_based_intent("what is the termination clause and indemnification liability")
    assert "clause" in out["stores"]
    assert out["doc_types"] == ["legal"]
    assert out["confidence"] >= 0.6


def test_rule_based_visual_query_routes_to_searchable_stores():
    # image_store is not searchable (migration 008). Visual queries route to the
    # stores where image-derived content actually lives: table + vector.
    out = intent._rule_based_intent("show me the revenue chart and the figures")
    assert "image" not in out["stores"]
    assert "table" in out["stores"]
    assert "vector" in out["stores"]


def test_rule_based_research_query():
    out = intent._rule_based_intent("summarize the study methodology and hypothesis")
    assert "research" in out["stores"]
    assert out["doc_types"] == ["research"]


def test_rule_based_ambiguous_searches_all_stores():
    out = intent._rule_based_intent("tell me something")
    assert set(out["stores"]) == {"vector", "clause", "research", "table"}
    assert out["doc_types"] is None
    assert out["confidence"] < 0.6


def test_classify_intent_falls_back_when_no_endpoint():
    with patch("app.config.settings") as s:
        s.GEMMA4_BASE_URL = ""
        out = intent.classify_intent("what is the termination clause")
    assert out["used_fallback"] is True
    assert "clause" in out["stores"]
