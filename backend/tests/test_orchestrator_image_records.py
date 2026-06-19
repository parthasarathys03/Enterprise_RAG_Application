from unittest.mock import patch
from app.models.document import ParsedDocument, ExtractedImage, BoundingBox
import app.services.ingestion_orchestrator as orch


def _doc_with_one_image():
    return ParsedDocument(
        doc_id="d1", filename="f.pdf", raw_text="", text_blocks=[], tables=[],
        page_count=1, word_count=0, has_tables=False, has_images=True,
        images=[ExtractedImage(image_index=0, page_number=2,
                               bbox=BoundingBox(1, 2, 3, 4),
                               png_bytes=b"\x89PNG", width=10, height=8)],
    )


def test_build_image_records_uploads_captions_and_collects():
    with patch.object(orch, "upload_file", return_value="images/d1/0.png") as up, \
         patch("app.services.image_analysis_service.describe_image",
               return_value={"caption": "chart", "ocr_text": "x"}):
        records, texts = orch._build_image_records(_doc_with_one_image(), "d1", "rag-documents")
    assert len(records) == 1
    rec = records[0]
    assert rec["storage_path"] == "images/d1/0.png"
    assert rec["storage_bucket"] == "rag-documents"
    assert rec["page_number"] == 2
    assert rec["caption"] == "chart" and rec["ocr_text"] == "x"
    assert rec["bbox"] == {"x1": 1, "y1": 2, "x2": 3, "y2": 4}
    assert texts == ["chart\nx"]
    up.assert_called_once()


def test_build_image_records_skips_failed_upload():
    with patch.object(orch, "upload_file", side_effect=RuntimeError("bucket down")), \
         patch("app.services.image_analysis_service.describe_image",
               return_value={"caption": "c", "ocr_text": ""}):
        records, texts = orch._build_image_records(_doc_with_one_image(), "d1", "rag-documents")
    assert records == [] and texts == []
