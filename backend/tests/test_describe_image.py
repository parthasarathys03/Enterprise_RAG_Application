import json
from unittest.mock import MagicMock, patch
import app.services.image_analysis_service as ias


def _gemma_response(content: str):
    resp = MagicMock()
    resp.json.return_value = {"choices": [{"message": {"content": content}}]}
    resp.raise_for_status.return_value = None
    return resp


def test_describe_image_parses_json_caption_and_ocr():
    payload = json.dumps({"caption": "Bar chart of revenue", "ocr_text": "Q1 100 Q2 200"})
    client = MagicMock()
    client.__enter__.return_value.post.return_value = _gemma_response(payload)
    with patch.object(ias, "httpx") as httpx_mod:
        httpx_mod.Client.return_value = client
        with patch("app.config.settings") as s:
            s.GEMMA4_BASE_URL = "http://gemma/v1"
            s.GEMMA4_API_KEY = ""
            s.GEMMA4_MODEL_NAME = "gemma-4-27b-it"
            s.GEMMA4_TIMEOUT_SECONDS = 30
            out = ias.describe_image(b"\x89PNG-fake")
    assert out["caption"] == "Bar chart of revenue"
    assert out["ocr_text"] == "Q1 100 Q2 200"


def test_describe_image_no_endpoint_returns_empty():
    with patch("app.config.settings") as s:
        s.GEMMA4_BASE_URL = ""
        out = ias.describe_image(b"\x89PNG-fake")
    assert out == {"caption": "", "ocr_text": ""}
