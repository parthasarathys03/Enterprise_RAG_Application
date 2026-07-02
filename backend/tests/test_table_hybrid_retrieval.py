"""Slice 4 — hybrid metadata-filtered table retrieval.

table_store now has populated fiscal_year, currency, table_category,
has_numeric_data, extraction_quality (migration 014 + Slices 1-3). This adds
an OPTIONAL structured prefilter on those columns, applied BEFORE the vector
ANN in _query_table_store / _query_table_store_parent_only.

These tests:
  1. Unit-test the WHERE-fragment builder (_table_filter_sql) in isolation.
  2. Verify _query_table_store / _query_table_store_parent_only issue
     byte-identical SQL shape when table_filters is None (no extra predicate),
     and include the predicate + params when filters are supplied.

No live DB: conn/cursor are mocked (same pattern as test_store_router.py).
No embeddings needed: a plain numpy vector stands in for a real query embedding.
"""
from unittest.mock import MagicMock

import numpy as np

import app.services.retriever_service as rs
from app.services.retriever_service import TableFilters, _table_filter_sql


# ── 1. WHERE-fragment builder ───────────────────────────────────────────────

def test_empty_filters_produce_no_predicate():
    sql, params = _table_filter_sql(None, alias="ts")
    assert sql == ""
    assert params == []


def test_default_table_filters_is_empty_noop():
    sql, params = _table_filter_sql(TableFilters(), alias="ts")
    assert sql == ""
    assert params == []


def test_currency_predicate():
    sql, params = _table_filter_sql(TableFilters(currency="USD"), alias="ts")
    assert sql == "AND ts.currency = %s"
    assert params == ["USD"]


def test_fiscal_year_predicate():
    sql, params = _table_filter_sql(TableFilters(fiscal_year="FY2024"), alias="ts")
    assert sql == "AND ts.fiscal_year = %s"
    assert params == ["FY2024"]


def test_table_category_predicate():
    sql, params = _table_filter_sql(TableFilters(table_category="income_statement"), alias="ts")
    assert sql == "AND ts.table_category = %s"
    assert params == ["income_statement"]


def test_numeric_only_predicate_has_no_param():
    sql, params = _table_filter_sql(TableFilters(numeric_only=True), alias="ts")
    assert sql == "AND ts.has_numeric_data = TRUE"
    assert params == []


def test_min_quality_medium_expands_to_medium_and_high():
    sql, params = _table_filter_sql(TableFilters(min_quality="medium"), alias="ts")
    assert sql == "AND ts.extraction_quality IN (%s, %s)"
    assert params == ["medium", "high"]


def test_min_quality_high_is_single_tier():
    sql, params = _table_filter_sql(TableFilters(min_quality="high"), alias="ts")
    assert sql == "AND ts.extraction_quality IN (%s)"
    assert params == ["high"]


def test_min_quality_low_includes_all_tiers():
    sql, params = _table_filter_sql(TableFilters(min_quality="low"), alias="ts")
    assert sql == "AND ts.extraction_quality IN (%s, %s, %s)"
    assert params == ["low", "medium", "high"]


def test_min_quality_case_insensitive():
    sql, params = _table_filter_sql(TableFilters(min_quality="MEDIUM"), alias="ts")
    assert sql == "AND ts.extraction_quality IN (%s, %s)"
    assert params == ["medium", "high"]


def test_invalid_min_quality_is_ignored_fail_open():
    # Malformed value → dropped, not raised. No predicate, no params.
    sql, params = _table_filter_sql(TableFilters(min_quality="platinum"), alias="ts")
    assert sql == ""
    assert params == []


def test_combined_filters_join_with_and_and_preserve_param_order():
    filters = TableFilters(
        currency="USD", fiscal_year="FY2024", table_category="income_statement",
        numeric_only=True, min_quality="medium",
    )
    sql, params = _table_filter_sql(filters, alias="ts")
    assert sql == (
        "AND ts.currency = %s AND ts.fiscal_year = %s AND ts.table_category = %s "
        "AND ts.has_numeric_data = TRUE AND ts.extraction_quality IN (%s, %s)"
    )
    assert params == ["USD", "FY2024", "income_statement", "medium", "high"]


def test_alias_is_respected():
    sql, _ = _table_filter_sql(TableFilters(currency="USD"), alias="table_store")
    assert sql == "AND table_store.currency = %s"


def test_table_filters_is_empty_helper():
    assert TableFilters().is_empty() is True
    assert TableFilters(currency="USD").is_empty() is False
    assert TableFilters(numeric_only=True).is_empty() is False
    assert TableFilters(min_quality="high").is_empty() is False


# ── 2. _query_table_store / _query_table_store_parent_only SQL shape ───────

def _make_conn():
    """Mock conn whose cursor() supports `with conn.cursor() as cur:` and
    records every executed (sql, params) pair. fetchall() returns [] so the
    RetrievedChunk-building loop is a no-op — we only care about the SQL sent."""
    cur = MagicMock()
    cur.fetchall.return_value = []
    cur.__enter__ = MagicMock(return_value=cur)
    cur.__exit__ = MagicMock(return_value=False)
    conn = MagicMock()
    conn.cursor.return_value = cur
    return conn, cur


def _embedding():
    return np.zeros(8, dtype=np.float32)


def test_parent_only_no_filters_matches_pre_slice4_sql(monkeypatch):
    """With table_filters=None, the parent-only query must NOT contain any of
    the Slice 4 filter columns — i.e. it's identical to pre-Slice-4 SQL."""
    conn, cur = _make_conn()
    rs._query_table_store_parent_only(conn, _embedding(), None, None, 15)

    sql = cur.execute.call_args[0][0]
    params = cur.execute.call_args[0][1]

    for col in ("currency", "fiscal_year", "table_category", "has_numeric_data", "extraction_quality"):
        assert col not in sql
    # emb, emb, top_k only (no type/doc/filter params supplied)
    assert params[-1] == 15


def test_parent_only_with_filters_adds_predicate_and_params(monkeypatch):
    conn, cur = _make_conn()
    filters = TableFilters(currency="USD", fiscal_year="FY2024")
    rs._query_table_store_parent_only(conn, _embedding(), None, None, 15, table_filters=filters)

    sql = cur.execute.call_args[0][0]
    params = cur.execute.call_args[0][1]

    assert "ts.currency = %s" in sql
    assert "ts.fiscal_year = %s" in sql
    assert "USD" in params
    assert "FY2024" in params
    assert params[-1] == 15  # LIMIT is still the last param


def test_query_table_store_child_path_no_filters_matches_pre_slice4_sql(monkeypatch):
    """TABLE_CHILD_SEARCH_ENABLED path (default True): no filters => the child
    JOIN query has no Slice 4 filter columns either."""
    from app.config import settings
    monkeypatch.setattr(settings, "TABLE_CHILD_SEARCH_ENABLED", True)

    conn, cur = _make_conn()
    rs._query_table_store(conn, _embedding(), None, None, 15)

    # Two SELECTs are issued: the child JOIN query, then the parent-only fallback.
    all_sqls = [call.args[0] for call in cur.execute.call_args_list]
    assert len(all_sqls) == 2
    for sql in all_sqls:
        for col in ("has_numeric_data", "extraction_quality", "table_category"):
            assert col not in sql


def test_query_table_store_child_path_with_filters_applies_to_both_queries(monkeypatch):
    """Filters must reach BOTH the child-join query and the parent-only
    fallback, so filtered tables stay consistent across both paths."""
    from app.config import settings
    monkeypatch.setattr(settings, "TABLE_CHILD_SEARCH_ENABLED", True)

    conn, cur = _make_conn()
    filters = TableFilters(table_category="income_statement", numeric_only=True)
    rs._query_table_store(conn, _embedding(), None, None, 15, table_filters=filters)

    all_calls = cur.execute.call_args_list
    assert len(all_calls) == 2
    for call in all_calls:
        sql, params = call.args[0], call.args[1]
        assert "ts.table_category = %s" in sql
        assert "ts.has_numeric_data = TRUE" in sql
        assert "income_statement" in params


def test_query_table_store_disabled_child_search_delegates_with_filters(monkeypatch):
    """TABLE_CHILD_SEARCH_ENABLED=False → single parent-only call, filters
    still forwarded."""
    from app.config import settings
    monkeypatch.setattr(settings, "TABLE_CHILD_SEARCH_ENABLED", False)

    conn, cur = _make_conn()
    filters = TableFilters(currency="INR")
    rs._query_table_store(conn, _embedding(), None, None, 15, table_filters=filters)

    assert cur.execute.call_count == 1
    sql, params = cur.execute.call_args[0]
    assert "ts.currency = %s" in sql
    assert "INR" in params


def test_query_table_store_disabled_child_search_no_filters_unchanged(monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "TABLE_CHILD_SEARCH_ENABLED", False)

    conn, cur = _make_conn()
    rs._query_table_store(conn, _embedding(), None, None, 15)

    assert cur.execute.call_count == 1
    sql = cur.execute.call_args[0][0]
    for col in ("currency", "fiscal_year", "table_category", "has_numeric_data", "extraction_quality"):
        assert col not in sql
