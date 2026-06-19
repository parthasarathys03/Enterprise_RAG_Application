from app.services.retriever_service import _rows_to_image_chunks


def test_rows_to_image_chunks_maps_fields():
    # row order: id, document_id, caption, ocr_text, page_number, image_storage_path,
    #            distance, filename, doctype, pdf_storage_path, pdf_bucket, bbox
    rows = [("img-1", "doc-1", "Revenue chart", "Q1 100", 4,
             "images/doc-1/0.png", 0.12, "report.pdf", "financial",
             "documents/doc-1.pdf", "rag-documents", {"x1": 1, "y1": 2, "x2": 3, "y2": 4})]
    chunks = _rows_to_image_chunks(rows)
    assert len(chunks) == 1
    c = chunks[0]
    assert c.store_type == "image"
    assert c.chunk_id == "img-1"
    assert c.document_id == "doc-1"
    assert c.caption == "Revenue chart"
    assert c.ocr_text == "Q1 100"
    assert "Revenue chart" in c.text and "Q1 100" in c.text
    assert c.page_number == 4
    assert c.image_storage_path == "images/doc-1/0.png"
    assert abs(c.distance - 0.12) < 1e-9
    assert c.document_filename == "report.pdf"
    assert c.document_type == "financial"
    assert c.pdf_storage_path == "documents/doc-1.pdf"
    assert c.pdf_bucket == "rag-documents"
    assert c.bbox == {"x1": 1, "y1": 2, "x2": 3, "y2": 4}
