"""Tests for _rows_to_image_chunks with the new structured_content-based contract."""
from app.services.retriever_service import _rows_to_image_chunks


def test_rows_to_image_chunks_maps_fields():
    # New row order: id, document_id, structured_content, ocr_text, page_number,
    #                image_storage_path, distance, filename, doctype,
    #                pdf_storage_path, pdf_bucket, bbox
    rows = [("img-1", "doc-1", "Revenue chart showing Q1 and Q2 figures", "Q1 100", 4,
             "images/doc-1/0.png", 0.12, "report.pdf", "financial",
             "documents/doc-1.pdf", "rag-documents", {"x1": 1, "y1": 2, "x2": 3, "y2": 4})]
    chunks = _rows_to_image_chunks(rows)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.store_type == "image"
    assert c.chunk_id == "img-1"
    assert c.document_id == "doc-1"

    # caption must be None in the new contract
    assert c.caption is None

    # ocr_text is set from raw ocr column
    assert c.ocr_text == "Q1 100"

    # text is built from structured_content + ocr_text
    assert "Revenue chart showing Q1 and Q2 figures" in c.text
    assert "Q1 100" in c.text

    assert c.page_number == 4
    assert c.image_storage_path == "images/doc-1/0.png"
    assert abs(c.distance - 0.12) < 1e-9
    assert c.document_filename == "report.pdf"
    assert c.document_type == "financial"
    assert c.pdf_storage_path == "documents/doc-1.pdf"
    assert c.pdf_bucket == "rag-documents"
    assert c.bbox == {"x1": 1, "y1": 2, "x2": 3, "y2": 4}


def test_rows_to_image_chunks_structured_content_only():
    """When structured_content is set and ocr_text is empty, text equals structured_content."""
    rows = [("img-2", "doc-2", "A diagram of the system architecture", "", 1,
             "images/doc-2/0.png", 0.25, "arch.pdf", "research",
             "documents/doc-2.pdf", "rag-documents", None)]
    chunks = _rows_to_image_chunks(rows)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.caption is None
    assert c.ocr_text is None
    assert c.text == "A diagram of the system architecture"


def test_rows_to_image_chunks_no_content_fallback():
    """When both structured_content and ocr_text are empty, text falls back to '(image)'."""
    rows = [("img-3", "doc-3", "", "", 2,
             "images/doc-3/0.png", 0.5, "doc.pdf", "policy",
             None, None, None)]
    chunks = _rows_to_image_chunks(rows)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.text == "(image)"
    assert c.caption is None
