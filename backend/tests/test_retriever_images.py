from app.services.retriever_service import _rows_to_image_chunks


def test_rows_to_image_chunks_maps_fields():
    # row order: id, document_id, caption, ocr_text, page_number, storage_path, distance, filename, doctype
    rows = [("img-1", "doc-1", "Revenue chart", "Q1 100", 4,
             "images/doc-1/0.png", 0.12, "report.pdf", "financial")]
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
