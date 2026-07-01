"""
Tests for Feature 1.5 — scalable table vectorization (parent/child row-windows).

Locks the core contract:
  - a large table is split into many bounded child windows (not 1 useless vector)
  - every data row is covered exactly once (no loss, no gaps) when no overlap
  - each window carries repeated header context for standalone embedding
  - one parent summary text per table (aligned to input order), always present
  - edge cases: empty table → 0 children (still 1 summary), tiny table → 1 window
  - cost bounding: windows are coarsened to stay under max_windows_per_table

No model / DB / network — pure windowing math, safe for the default (fast) run.
"""
from __future__ import annotations

from app.models.document import ExtractedTable
from app.services.table_chunker import (
    build_row_windows,
    build_table_summary_text,
    chunk_tables,
    serialize_row,
)


def _make_table(n_rows: int, table_index: int = 0, caption: str = "Employee Records") -> ExtractedTable:
    headers = ["ID", "Name", "Dept", "Salary"]
    depts = ["Eng", "Sales", "HR", "Ops"]
    rows = [
        [str(i), f"Person{i}", depts[i % 4], str(50000 + i * 100)]
        for i in range(n_rows)
    ]
    return ExtractedTable(
        table_index=table_index,
        page_number=1,
        headers=headers,
        rows=rows,
        caption=caption,
        raw_text="",
        markdown_text="",
    )


# ─────────────────────────────────────────────────────────────────────────────
# serialize_row
# ─────────────────────────────────────────────────────────────────────────────

class TestSerializeRow:
    def test_pairs_headers_with_values(self):
        assert serialize_row(["A", "B"], ["1", "2"]) == "A: 1; B: 2"

    def test_extra_cells_get_synthetic_header(self):
        out = serialize_row(["A"], ["1", "2"])
        assert "A: 1" in out and "col_1: 2" in out

    def test_none_cell_becomes_empty_string(self):
        assert serialize_row(["A"], [None]) == "A: "


# ─────────────────────────────────────────────────────────────────────────────
# build_row_windows — the core windowing
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildRowWindows:
    def test_large_table_produces_many_bounded_windows(self):
        table = _make_table(500)
        windows = build_row_windows(table, max_tokens=256, max_rows=25, overlap_rows=0)
        # ~20 windows for a 500-row table (was 1 useless summary vector before 1.5)
        assert 15 <= len(windows) <= 40, f"expected ~20 windows, got {len(windows)}"

    def test_no_window_exceeds_max_rows(self):
        table = _make_table(500)
        windows = build_row_windows(table, max_tokens=256, max_rows=25, overlap_rows=0)
        for w in windows:
            assert (w.row_end - w.row_start + 1) <= 25

    def test_every_row_covered_exactly_once_without_overlap(self):
        table = _make_table(500)
        windows = build_row_windows(table, max_tokens=256, max_rows=25, overlap_rows=0)
        covered: list[int] = []
        for w in windows:
            covered.extend(range(w.row_start, w.row_end + 1))
        assert covered == list(range(500)), "rows must be contiguous, no gaps or dupes"

    def test_each_window_repeats_header_context(self):
        table = _make_table(100)
        windows = build_row_windows(table, max_tokens=256, max_rows=25)
        for w in windows:
            assert w.serialized_text.startswith("Table: Employee Records")
            assert "Columns: ID, Name, Dept, Salary" in w.serialized_text.splitlines()[0]

    def test_chunk_indices_are_sequential(self):
        table = _make_table(100)
        windows = build_row_windows(table, max_tokens=256, max_rows=25)
        assert [w.chunk_index for w in windows] == list(range(len(windows)))

    def test_empty_table_yields_no_windows(self):
        table = _make_table(0)
        assert build_row_windows(table) == []

    def test_overlap_repeats_rows_between_windows(self):
        table = _make_table(100)
        no_overlap = build_row_windows(table, max_tokens=256, max_rows=25, overlap_rows=0)
        overlap = build_row_windows(table, max_tokens=256, max_rows=25, overlap_rows=5)
        # Overlap re-includes rows → strictly more windows to cover the same rows.
        assert len(overlap) > len(no_overlap)


# ─────────────────────────────────────────────────────────────────────────────
# build_table_summary_text — the parent vector text
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildTableSummaryText:
    def test_summary_includes_caption_columns_and_sample(self):
        table = _make_table(10)
        summary = build_table_summary_text(table)
        assert "Table: Employee Records" in summary
        assert "Columns: ID, Name, Dept, Salary" in summary
        assert "Sample rows:" in summary

    def test_summary_caps_sample_at_three_rows(self):
        table = _make_table(100)
        summary = build_table_summary_text(table)
        # header line + columns + "Sample rows:" + 3 sample lines = 6 lines max
        sample_lines = [ln for ln in summary.splitlines() if ln.startswith("  ")]
        assert len(sample_lines) == 3


# ─────────────────────────────────────────────────────────────────────────────
# chunk_tables — the orchestrator entry point
# ─────────────────────────────────────────────────────────────────────────────

class TestChunkTables:
    def test_returns_children_and_one_summary_per_table(self):
        tables = [_make_table(500, 0), _make_table(2, 1), _make_table(0, 2)]
        children, summaries = chunk_tables(tables, max_tokens=256, max_rows=25)
        # One summary per input table, in order, always.
        assert len(summaries) == 3
        # 500-row table → many children; 2-row → 1; 0-row → 0.
        idx0 = [c for c in children if c.table_index == 0]
        idx1 = [c for c in children if c.table_index == 1]
        idx2 = [c for c in children if c.table_index == 2]
        assert len(idx0) >= 15
        assert len(idx1) == 1
        assert len(idx2) == 0

    def test_children_reference_correct_table_index(self):
        tables = [_make_table(50, 3), _make_table(50, 7)]
        children, _ = chunk_tables(tables, max_tokens=256, max_rows=25)
        seen = {c.table_index for c in children}
        assert seen == {3, 7}

    def test_cost_bound_coarsens_windows_over_cap(self):
        # 500 rows with a tiny cap forces coarsening (more rows per window).
        table = _make_table(500)
        children, _ = chunk_tables(
            [table], max_tokens=256, max_rows=25, max_windows_per_table=5
        )
        assert len(children) <= 5
        assert all(c.chunk_metadata.get("coarsened") for c in children)
        # Coarsened windows still cover every row exactly once.
        covered: list[int] = []
        for c in sorted(children, key=lambda x: x.row_start):
            covered.extend(range(c.row_start, c.row_end + 1))
        assert covered == list(range(500))
