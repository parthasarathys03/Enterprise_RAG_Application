"""Tests for _build_image_records with the new ocr_image + analyze_image contract."""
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


_ANALYSIS_RESULT = {
    "structured_content": "Revenue table: Q1=100 Q2=200",
    "vlm_ocr_text": "Q1 100 Q2 200 (vlm)",
    "detected_store": "table_store",
    "confidence": 0.91,
    "reason_for_store_selection": "Tabular financial data",
    "content_type": "table",
}


def test_build_image_records_new_contract():
    """Records must have new keys (ocr_text raw, structured_content, detected_store,
    content_type, image_metadata) and NO caption key."""
    with patch.object(orch, "upload_file", return_value="images/d1/0.png"), \
         patch("app.services.ocr_service.ocr_image", return_value="Q1 100 Q2 200"), \
         patch("app.services.image_analysis_service.analyze_image",
               return_value=_ANALYSIS_RESULT):
        records, texts = orch._build_image_records(_doc_with_one_image(), "d1", "rag-documents")

    assert len(records) == 1
    rec = records[0]

    # Core location fields
    assert rec["storage_path"] == "images/d1/0.png"
    assert rec["storage_bucket"] == "rag-documents"
    assert rec["page_number"] == 2
    assert rec["bbox"] == {"x1": 1, "y1": 2, "x2": 3, "y2": 4}

    # New content fields
    assert rec["ocr_text"] == "Q1 100 Q2 200"
    assert rec["vlm_ocr_text"] == "Q1 100 Q2 200 (vlm)"
    assert rec["structured_content"] == "Revenue table: Q1=100 Q2=200"
    assert rec["detected_store"] == "table_store"
    assert rec["content_type"] == "table"

    # image_metadata carries confidence and reason
    assert "confidence" in rec["image_metadata"]
    assert "reason_for_store_selection" in rec["image_metadata"]
    assert abs(rec["image_metadata"]["confidence"] - 0.91) < 1e-6

    # NO caption key
    assert "caption" not in rec

    # embed_texts uses structured_content
    assert texts == ["Revenue table: Q1=100 Q2=200"]


def test_build_image_records_skips_failed_upload():
    with patch.object(orch, "upload_file", side_effect=RuntimeError("bucket down")), \
         patch("app.services.ocr_service.ocr_image", return_value="some ocr"), \
         patch("app.services.image_analysis_service.analyze_image",
               return_value=_ANALYSIS_RESULT):
        records, texts = orch._build_image_records(_doc_with_one_image(), "d1", "rag-documents")
    assert records == [] and texts == []


def test_build_image_records_ocr_failure_falls_back_to_empty():
    """ocr_image failure should be caught; analysis still runs with empty raw_ocr."""
    analysis_result = {
        "structured_content": "Chart showing revenue",
        "detected_store": "image_store",
        "confidence": 0.5,
        "reason_for_store_selection": "Figure with no table structure",
        "content_type": "figure",
    }
    with patch.object(orch, "upload_file", return_value="images/d1/0.png"), \
         patch("app.services.ocr_service.ocr_image", side_effect=RuntimeError("ocr failed")), \
         patch("app.services.image_analysis_service.analyze_image",
               return_value=analysis_result) as mock_analyze:
        records, texts = orch._build_image_records(_doc_with_one_image(), "d1", "rag-documents")

    assert len(records) == 1
    # analyze_image was called with empty string for raw_ocr
    mock_analyze.assert_called_once_with(b"\x89PNG", "")
    rec = records[0]
    assert rec["ocr_text"] == ""
    assert rec["structured_content"] == "Chart showing revenue"
    assert "caption" not in rec


def test_build_image_records_embed_texts_fallback_to_ocr():
    """When structured_content is empty, embed_texts should use raw_ocr."""
    analysis_result = {
        "structured_content": "",
        "detected_store": "image_store",
        "confidence": 0.0,
        "reason_for_store_selection": "VLM failed",
        "content_type": "figure",
    }
    with patch.object(orch, "upload_file", return_value="images/d1/0.png"), \
         patch("app.services.ocr_service.ocr_image", return_value="raw ocr fallback"), \
         patch("app.services.image_analysis_service.analyze_image",
               return_value=analysis_result):
        records, texts = orch._build_image_records(_doc_with_one_image(), "d1", "rag-documents")

    assert len(records) == 1
    assert texts == ["raw ocr fallback"]
