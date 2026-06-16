import os
import pytest

# Point to a test .env (or use defaults with dummy values for unit tests)
os.environ.setdefault("SUPABASE_PASSWORD", "test")
os.environ.setdefault("GEMMA4_BASE_URL", "")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")


@pytest.fixture
def sample_pdf_path(tmp_path):
    """
    Creates a minimal valid PDF in a temp directory.
    Replace with a real PDF path for integration tests.
    """
    try:
        from reportlab.pdfgen import canvas
        pdf_path = tmp_path / "test_document.pdf"
        c = canvas.Canvas(str(pdf_path))
        c.drawString(100, 750, "MANTHAN RAG Test Document")
        c.drawString(100, 730, "This is a policy document about data governance.")
        c.drawString(100, 710, "Section 1: Introduction")
        c.drawString(100, 690, "This policy applies to all employees and contractors.")
        c.drawString(100, 670, "Section 2: Scope")
        c.drawString(100, 650, "The scope of this policy covers all data processing activities.")
        c.save()
        return str(pdf_path)
    except ImportError:
        pytest.skip("reportlab not installed — skipping PDF creation fixture")
