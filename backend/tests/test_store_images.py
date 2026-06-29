"""Tests for _image_rows tuple order matching the 17-column contract."""
import numpy as np
from app.services.storage_service import _image_rows


def test_image_rows_shapes_and_serialization():
    """_image_rows must produce the 17-col tuple order:
    (document_id, image_index, page_number, bbox, storage_path, storage_bucket,
     mime_type, width, height, ocr_text, vlm_ocr_text, structured_content, embedding,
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
    embs = np.zeros((1, 1024), dtype="float32")
    rows = _image_rows("doc1", records, embs)
    assert len(rows) == 1
    row = rows[0]

    # New 17-column order
    assert row[0] == "doc1"           # document_id
    assert row[1] == 0                 # image_index
    assert row[2] == 3                 # page_number
    assert '"x1": 1' in row[3]        # bbox JSON
    assert row[4] == "images/doc1/0.png"   # storage_path
    assert row[5] == "rag-documents"  # storage_bucket
    assert row[6] == "image/png"      # mime_type
    assert row[7] == 100              # width
    assert row[8] == 50               # height
    assert row[9] == "Q1 10"          # ocr_text (raw OCR, index 9)
    assert row[10] == "Q1 10 (vlm)"   # vlm_ocr_text (index 10)
    assert row[11] == "Revenue table Q1=10"  # structured_content (index 11)
    assert len(row[12]) == 1024       # embedding list
    assert '"confidence"' in row[13]  # image_metadata JSON (index 13)
    assert row[14] == "table"         # content_type (index 14)
    assert row[15] == "table_store"   # detected_store (index 15)
    assert row[16] == "image_store"   # stored_in (index 16)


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
    embs = np.ones((1, 1024), dtype="float32")
    rows = _image_rows("doc2", records, embs)
    assert len(rows) == 1
    row = rows[0]
    # Tuple has exactly 17 elements
    assert len(row) == 17
    # detected_store is vector_store
    assert row[15] == "vector_store"
    # structured_content is set
    assert row[11] == "Policy text about data governance"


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
    embs = np.zeros((1, 1024), dtype="float32")
    rows = _image_rows("doc3", records, embs)
    row = rows[0]
    assert row[15] == "image_store"


import os
import pytest
from app.db.connection import get_db


@pytest.mark.slow
@pytest.mark.skipif(not os.getenv("RUN_DB_TESTS"), reason="needs live DB + a real document_id")
def test_insert_and_query_image():
    doc_id = os.environ["RUN_DB_TESTS"]  # set to an existing document_registry.id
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
    embs = np.random.rand(1, 1024).astype("float32")
    store_images(doc_id, rec, embs)
    with get_db() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT structured_content, ocr_text, vlm_ocr_text, detected_store "
            "FROM manthan_rag_working.image_store WHERE document_id=%s AND image_index=999",
            (doc_id,),
        )
        row = cur.fetchone()
        assert row[0] == "pytest structured content"
        assert row[1] == "pytest raw ocr"
        assert row[2] == "pytest vlm ocr"
        assert row[3] == "image_store"
        cur.execute(
            "DELETE FROM manthan_rag_working.image_store WHERE document_id=%s AND image_index=999",
            (doc_id,),
        )
