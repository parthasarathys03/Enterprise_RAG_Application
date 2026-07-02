"""Tests for the table-crop image lineage integrity gate.

Covers the confirmed silent-lineage-loss bug: when store_table_crop_images()
throws, crop_image_ids stayed {} and every table silently got
source_image_id=None with no error surfaced, while document_registry still
reported status='completed'.

_find_table_lineage_gap is the pure-function core of the fix: it flags any
table_index that had a crop-image candidate (an entry in table_image_records)
but has no registered id in crop_image_ids. Tables with no crop candidate at
all (pure pdf_grid tables) are correctly excluded.
"""
import app.services.ingestion_orchestrator as orch


def test_lineage_gap_empty_when_all_registered():
    """Crop registration succeeded for every candidate -> no gap, completes as before."""
    table_image_records = [
        {"table_index": 0, "caption": "Table 1", "ocr_text": ""},
        {"table_index": 2, "caption": "Table 3", "ocr_text": ""},
    ]
    crop_image_ids = {0: "uuid-0", 2: "uuid-2"}

    gap = orch._find_table_lineage_gap(table_image_records, crop_image_ids)

    assert gap == []


def test_lineage_gap_detects_total_registration_failure():
    """store_table_crop_images() threw -> crop_image_ids stayed {} -> every
    candidate table_index must be reported as a lineage gap, not silently
    dropped."""
    table_image_records = [
        {"table_index": 0, "caption": "Table 1", "ocr_text": ""},
        {"table_index": 1, "caption": "Table 2", "ocr_text": ""},
    ]
    crop_image_ids: dict = {}  # unchanged from initialization — registration failed

    gap = orch._find_table_lineage_gap(table_image_records, crop_image_ids)

    assert gap == [0, 1]


def test_lineage_gap_detects_partial_registration_failure():
    """Some crops registered, others didn't (e.g. batch embed partially failed) ->
    only the missing ones are flagged."""
    table_image_records = [
        {"table_index": 0, "caption": "Table 1", "ocr_text": ""},
        {"table_index": 1, "caption": "Table 2", "ocr_text": ""},
    ]
    crop_image_ids = {0: "uuid-0"}  # table_index 1 missing

    gap = orch._find_table_lineage_gap(table_image_records, crop_image_ids)

    assert gap == [1]


def test_lineage_gap_ignores_tables_with_no_crop_candidate():
    """Tables that never had an image crop at all (table_image_records has no
    entry for them) are legitimately pure pdf_grid tables — not a lineage
    failure, must not false-positive."""
    # table_image_records only has an entry for table_index 0; table_index 1
    # never had image_png_bytes and so was never a crop candidate.
    table_image_records = [
        {"table_index": 0, "caption": "Table 1", "ocr_text": ""},
    ]
    crop_image_ids = {0: "uuid-0"}

    gap = orch._find_table_lineage_gap(table_image_records, crop_image_ids)

    assert gap == []


def test_lineage_gap_no_candidates_at_all():
    """Document has no table crops whatsoever (all pdf_grid) -> no gap possible."""
    gap = orch._find_table_lineage_gap([], {})
    assert gap == []


def test_lineage_gap_falsy_id_treated_as_missing():
    """A registered-but-falsy id (None/'' ) counts as not-registered — guards
    against a registration function returning a dict with None values instead
    of omitting the key."""
    table_image_records = [{"table_index": 0, "caption": "Table 1", "ocr_text": ""}]
    crop_image_ids = {0: None}

    gap = orch._find_table_lineage_gap(table_image_records, crop_image_ids)

    assert gap == [0]
