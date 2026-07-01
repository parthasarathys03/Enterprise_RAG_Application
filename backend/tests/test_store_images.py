"""Tests for _image_rows tuple order matching the 16-column contract.

image_store is a PURE repository (migration 008): NO embedding column. The tuple
is 16 columns and _image_rows takes (document_id, records) only.
"""
import os

import pytest

from app.services.storage_service import _image_rows


def test_image_rows_shapes_and_serialization():
    """_image_rows must produce the 16-col tuple order:
    (document_id, image_index, page_number, bbox, storage_path, storage_bucket,
     mime_type, width, height, ocr_text, vlm_ocr_text, structured_content,
     image_metadata, content_type, detected_store, stored_in)
    """
    records = [{
        "image_index": 0, "page_number": 3,
        "bbox": {"x1": 1, "y1": 2, "x2": 3, "y2": 4},
        "storage_path": "images/doc1/0.png", "storage_bucket": "rag-documents",
        "mime_type": "image/png", "width": 100, "height": 50,
        "ocr_text": "Q1 10",
        "vlm_ocr_text": "Q1 10 (vlm)",
        "structured_content": "Revenue table Q1=10",
        "content_type": "table",
        "detected_store": "table_store",
        "image_metadata": {"confidence": 0.9, "reason_for_store_selection": "table"},
    }]
    rows = _image_rows("doc1", records)
    assert len(rows) == 1
    row = rows[0]

    assert len(row) == 20              # NO embedding; +4 prefilter tracking cols
    assert row[0] == "doc1"           # document_id
    assert row[1] == 0                 # image_index
    assert row[2] == 3                 # page_number
    assert '"x1": 1' in row[3]        # bbox JSON
    assert row[4] == "images/doc1/0.png"   # storage_path
    assert row[5] == "rag-documents"  # storage_bucket
    assert row[6] == "image/png"      # mime_type
    assert row[7] == 100              # width
    assert row[8] == 50               # height
    assert row[9] == "Q1 10"          # ocr_text (index 9)
    assert row[10] == "Q1 10 (vlm)"   # vlm_ocr_text (index 10)
    assert row[11] == "Revenue table Q1=10"  # structured_content (index 11)
    assert '"confidence"' in row[12]  # image_metadata JSON (index 12)
    assert row[13] == "table"         # content_type (index 13)
    assert row[14] == "table_store"   # detected_store (index 14)
    assert row[15] == "image_store"   # stored_in — starts at image_store; flipped to the
                                       # destination store by store_image_derived_chunks when routed
    # ── prefilter tracking columns (default when record omits them) ──
    assert row[16] == "VLM_PROCESSED"  # processing_status (default)
    assert row[17] is None            # skip_reason
    assert row[18] is None            # filter_stage
    assert row[19] is None            # image_type


def test_image_rows_no_caption_key():
    """Records must not require a caption key; there is no caption in the tuple."""
    records = [{
        "image_index": 1, "page_number": 1,
        "bbox": None,
        "storage_path": "images/doc2/1.png", "storage_bucket": "rag-documents",
        "mime_type": "image/png", "width": 200, "height": 100,
        "ocr_text": "some ocr",
        "vlm_ocr_text": "some ocr vlm",
        "structured_content": "Policy text about data governance",
        "content_type": "text",
        "detected_store": "vector_store",
        "image_metadata": {},
    }]
    rows = _image_rows("doc2", records)
    assert len(rows) == 1
    row = rows[0]
    assert len(row) == 20
    assert row[14] == "vector_store"          # detected_store
    assert row[11] == "Policy text about data governance"  # structured_content


def test_image_rows_defaults_detected_store_to_image_store():
    """When detected_store is missing from record, tuple defaults to image_store."""
    records = [{
        "image_index": 2, "page_number": 5,
        "bbox": None,
        "storage_path": "images/doc3/2.png", "storage_bucket": "rag-documents",
        "mime_type": "image/png", "width": 50, "height": 50,
        "ocr_text": "",
        "vlm_ocr_text": "",
        "structured_content": "",
        "content_type": "figure",
        "image_metadata": {},
        # no detected_store key
    }]
    rows = _image_rows("doc3", records)
    row = rows[0]
    assert row[14] == "image_store"


@pytest.mark.slow
@pytest.mark.skipif(not os.getenv("RUN_DB_TESTS"), reason="needs live DB + a real document_id")
def test_insert_and_query_image():
    doc_id = os.environ["RUN_DB_TESTS"]  # set to an existing document_registry.id
    from app.db.connection import get_db
    from app.services.storage_service import store_images
    rec = [{
        "image_index": 999, "page_number": 1, "bbox": None,
        "storage_path": f"images/{doc_id}/test.png", "storage_bucket": "rag-documents",
        "mime_type": "image/png", "width": 10, "height": 10,
        "ocr_text": "pytest raw ocr",
        "vlm_ocr_text": "pytest vlm ocr",
        "structured_content": "pytest structured content",
        "content_type": "figure",
        "detected_store": "image_store",
        "image_metadata": {},
    }]
    store_images(doc_id, rec)
    with get_db() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT structured_content, ocr_text, vlm_ocr_text, detected_store "
            "FROM manthan_rag_working.image_store WHERE document_id=%s AND image_index=999",
            (doc_id,),
        )
        row = cur.fetchone()
        assert row[0] == "pytest structured content"
        assert row[3] == "image_store"
        cur.execute(
            "DELETE FROM manthan_rag_working.image_store WHERE document_id=%s AND image_index=999",
            (doc_id,),
        )
