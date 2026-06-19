import numpy as np
from app.services.storage_service import _image_rows


def test_image_rows_shapes_and_serialization():
    records = [{
        "image_index": 0, "page_number": 3,
        "bbox": {"x1": 1, "y1": 2, "x2": 3, "y2": 4},
        "storage_path": "images/doc1/0.png", "storage_bucket": "rag-documents",
        "mime_type": "image/png", "width": 100, "height": 50,
        "caption": "A chart", "ocr_text": "Q1 10", "image_metadata": {"k": "v"},
    }]
    embs = np.zeros((1, 1024), dtype="float32")
    rows = _image_rows("doc1", records, embs)
    assert len(rows) == 1
    row = rows[0]
    # (document_id, image_index, page_number, bbox_json, storage_path, storage_bucket,
    #  mime_type, width, height, caption, ocr_text, embedding_list, metadata_json)
    assert row[0] == "doc1"
    assert row[1] == 0
    assert row[2] == 3
    assert '"x1": 1' in row[3]
    assert row[4] == "images/doc1/0.png"
    assert row[5] == "rag-documents"
    assert row[6] == "image/png"
    assert row[7] == 100 and row[8] == 50
    assert row[9] == "A chart" and row[10] == "Q1 10"
    assert len(row[11]) == 1024
    assert '"k": "v"' in row[12]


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
        "caption": "pytest image", "ocr_text": "", "image_metadata": {},
    }]
    embs = np.random.rand(1, 1024).astype("float32")
    store_images(doc_id, rec, embs)
    with get_db() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT caption FROM manthan_rag_working.image_store WHERE document_id=%s AND image_index=999",
            (doc_id,),
        )
        assert cur.fetchone()[0] == "pytest image"
        cur.execute("DELETE FROM manthan_rag_working.image_store WHERE document_id=%s AND image_index=999", (doc_id,))
