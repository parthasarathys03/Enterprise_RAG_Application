"""Unit tests for document_parser._detect_merged_cells (deferred typed/merged-
cell span model, scoped fix).

Pure: uses lightweight fakes for Docling's table.data.table_cells shape (each
cell exposes row_span/col_span/text) — no real Docling model or PDF needed.
"""
from types import SimpleNamespace

from app.services.document_parser import _detect_merged_cells


def _cell(text="x", row_span=1, col_span=1):
    return SimpleNamespace(text=text, row_span=row_span, col_span=col_span)


def _table(cells):
    return SimpleNamespace(data=SimpleNamespace(table_cells=cells))


def test_no_merged_cells_when_all_spans_are_one():
    table = _table([_cell(), _cell(), _cell(row_span=1, col_span=1)])
    result = _detect_merged_cells(table)
    assert result == {
        "has_merged_cells": False,
        "max_row_span": 1,
        "max_col_span": 1,
        "spanned_cell_count": 0,
    }


def test_detects_row_span_merge():
    table = _table([_cell(), _cell(row_span=3), _cell()])
    result = _detect_merged_cells(table)
    assert result["has_merged_cells"] is True
    assert result["max_row_span"] == 3
    assert result["max_col_span"] == 1
    assert result["spanned_cell_count"] == 1


def test_detects_col_span_merge():
    table = _table([_cell(), _cell(col_span=2), _cell(col_span=4)])
    result = _detect_merged_cells(table)
    assert result["has_merged_cells"] is True
    assert result["max_col_span"] == 4
    assert result["spanned_cell_count"] == 2


def test_detects_mixed_row_and_col_spans_counts_each_once():
    table = _table([_cell(row_span=2, col_span=3), _cell(), _cell(row_span=2)])
    result = _detect_merged_cells(table)
    assert result["has_merged_cells"] is True
    assert result["max_row_span"] == 2
    assert result["max_col_span"] == 3
    assert result["spanned_cell_count"] == 2   # two distinct cells with span > 1


def test_empty_table_cells_yields_no_merge():
    table = _table([])
    result = _detect_merged_cells(table)
    assert result["has_merged_cells"] is False


def test_missing_table_cells_attribute_fails_open():
    table = SimpleNamespace(data=SimpleNamespace())  # no table_cells at all
    result = _detect_merged_cells(table)
    assert result == {
        "has_merged_cells": False,
        "max_row_span": 1,
        "max_col_span": 1,
        "spanned_cell_count": 0,
    }


def test_missing_data_attribute_fails_open():
    table = SimpleNamespace()  # no .data at all
    result = _detect_merged_cells(table)
    assert result["has_merged_cells"] is False


def test_cells_missing_span_attrs_default_to_one():
    # A cell object that simply doesn't expose row_span/col_span (e.g. a
    # different Docling version) must not crash — treated as span 1.
    bare_cell = SimpleNamespace(text="bare")
    table = _table([bare_cell])
    result = _detect_merged_cells(table)
    assert result["has_merged_cells"] is False


def test_none_span_values_default_to_one():
    table = _table([_cell(row_span=None, col_span=None)])
    result = _detect_merged_cells(table)
    assert result["has_merged_cells"] is False
    assert result["max_row_span"] == 1
    assert result["max_col_span"] == 1
