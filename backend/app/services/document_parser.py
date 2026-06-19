"""
Docling-based document parser.
Converts a PDF file into a ParsedDocument containing text blocks and tables.
"""
import io
import logging
import re
from pathlib import Path
from typing import Optional

from app.core.exceptions import ParsingError
from app.models.document import (
    BoundingBox,
    ExtractedImage,
    ExtractedTable,
    ParsedDocument,
    TextBlock,
)

logger = logging.getLogger(__name__)


def _simple_token_count(text: str) -> int:
    return max(1, len(text.split()))


def _pil_to_png_bytes(pil_image) -> tuple[bytes, int, int]:
    """Encode a PIL image to PNG bytes; return (bytes, width, height)."""
    buf = io.BytesIO()
    rgb = pil_image.convert("RGB") if pil_image.mode not in ("RGB", "RGBA") else pil_image
    rgb.save(buf, format="PNG")
    return buf.getvalue(), pil_image.width, pil_image.height


def parse_document(file_path: str, doc_id: str) -> ParsedDocument:
    """
    Parse a PDF with Docling. Falls back to raw text extraction on failure.
    """
    path = Path(file_path)
    if not path.exists():
        raise ParsingError(path.name, "File not found")

    try:
        return _parse_with_docling(path, doc_id)
    except Exception as exc:
        logger.warning("Docling parse failed for %s: %s — using fallback", path.name, exc)
        return _parse_fallback(path, doc_id)


def _parse_with_docling(path: Path, doc_id: str) -> ParsedDocument:
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions

    # Store models locally — bypasses HF hub's symlink-based cache which
    # requires SeCreateSymbolicLinkPrivilege (WinError 1314 on Windows
    # without Developer Mode). Local path uses plain file copies instead.
    artifacts_dir = Path(__file__).resolve().parent.parent.parent / "docling_models"
    artifacts_dir.mkdir(exist_ok=True)

    pipeline_options = PdfPipelineOptions(
        do_ocr=True,
        do_table_structure=True,
        artifacts_path=artifacts_dir,
        generate_picture_images=True,
        generate_table_images=True,
        images_scale=2.0,
    )
    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )
    result = converter.convert(str(path))
    doc = result.document

    # ── Text blocks ───────────────────────────────────────────
    text_blocks: list[TextBlock] = []
    raw_parts: list[str] = []
    current_section: Optional[str] = None
    current_level: Optional[int] = None
    image_pages: set[int] = set()
    images: list[ExtractedImage] = []

    for item, _ in doc.iterate_items():
        item_type = type(item).__name__

        if item_type == "SectionHeaderItem":
            current_section = item.text
            current_level = getattr(item, "level", 1)
            text_blocks.append(TextBlock(
                text=item.text,
                page_number=_get_page(item),
                block_type="header",
                section_title=current_section,
                section_level=current_level,
                bbox=_get_bbox(item),
                token_count=_simple_token_count(item.text),
            ))
            raw_parts.append(item.text)

        elif item_type == "TextItem":
            text_blocks.append(TextBlock(
                text=item.text,
                page_number=_get_page(item),
                block_type="paragraph",
                section_title=current_section,
                section_level=current_level,
                bbox=_get_bbox(item),
                token_count=_simple_token_count(item.text),
            ))
            raw_parts.append(item.text)

        elif item_type == "ListItem":
            text_blocks.append(TextBlock(
                text=item.text,
                page_number=_get_page(item),
                block_type="list",
                section_title=current_section,
                section_level=current_level,
                bbox=_get_bbox(item),
                token_count=_simple_token_count(item.text),
            ))
            raw_parts.append(item.text)

        elif item_type == "PictureItem":
            # Track pages that contain embedded images, and extract the cropped image.
            pg = _get_page(item)
            if pg not in image_pages:
                image_pages.add(pg)
            try:
                pil = item.get_image(doc)
                if pil is not None:
                    png, w, h = _pil_to_png_bytes(pil)
                    images.append(ExtractedImage(
                        image_index=len(images),
                        page_number=pg,
                        bbox=_get_bbox(item),
                        png_bytes=png,
                        width=w,
                        height=h,
                    ))
            except Exception as img_exc:
                logger.warning("Picture extraction failed on page %s: %s", pg, img_exc)

    # ── Tables ────────────────────────────────────────────────
    tables: list[ExtractedTable] = []
    for idx, table in enumerate(doc.tables):
        headers, rows = _parse_table_data(table)
        table_png = None
        try:
            tpil = table.get_image(doc)
            if tpil is not None:
                table_png, _, _ = _pil_to_png_bytes(tpil)
        except Exception:
            table_png = None
        tables.append(ExtractedTable(
            table_index=idx,
            page_number=_get_table_page(table),
            headers=headers,
            rows=rows,
            caption=getattr(table, "caption", None),
            bbox=_get_table_bbox(table),
            raw_text=_table_to_text(headers, rows),
            markdown_text=_table_to_markdown(headers, rows),
            image_png_bytes=table_png,
        ))

    raw_text = "\n\n".join(raw_parts)
    word_count = len(raw_text.split())

    # ── PDF metadata ──────────────────────────────────────────
    metadata: dict = {}
    if hasattr(doc, "metadata") and doc.metadata:
        m = doc.metadata
        metadata["title"] = getattr(m, "title", None)
        metadata["author"] = getattr(m, "author", None)
        metadata["creation_date"] = str(getattr(m, "creation_date", None))

    return ParsedDocument(
        doc_id=doc_id,
        filename=path.name,
        raw_text=raw_text,
        text_blocks=text_blocks,
        tables=tables,
        page_count=len(doc.pages) if hasattr(doc, "pages") else 1,
        word_count=word_count,
        has_tables=len(tables) > 0,
        has_images=len(image_pages) > 0,
        image_page_numbers=sorted(image_pages),
        images=images,
        metadata=metadata,
    )


def _parse_fallback(path: Path, doc_id: str) -> ParsedDocument:
    """Minimal fallback using PyMuPDF if Docling fails."""
    try:
        import fitz  # PyMuPDF
        pdf = fitz.open(str(path))
        pages_text = [page.get_text() for page in pdf]
        raw_text = "\n\n".join(pages_text)
        pdf.close()
        page_count = len(pages_text)
    except Exception:
        raw_text = ""
        page_count = 0

    blocks = [
        TextBlock(
            text=para.strip(),
            page_number=i + 1,
            block_type="paragraph",
            token_count=_simple_token_count(para.strip()),
        )
        for i, page_text in enumerate(raw_text.split("\n\n"))
        for para in [page_text.strip()]
        if para.strip()
    ]

    return ParsedDocument(
        doc_id=doc_id,
        filename=path.name,
        raw_text=raw_text,
        text_blocks=blocks,
        tables=[],
        page_count=page_count,
        word_count=len(raw_text.split()),
        has_tables=False,
        has_images=False,
        metadata={},
    )


# ── Helpers ───────────────────────────────────────────────────

def _get_page(item) -> int:
    try:
        return item.prov[0].page_no if item.prov else 1
    except Exception:
        return 1


def _get_bbox(item) -> Optional[BoundingBox]:
    try:
        b = item.prov[0].bbox
        return BoundingBox(x1=b.l, y1=b.t, x2=b.r, y2=b.b)
    except Exception:
        return None


def _get_table_page(table) -> int:
    try:
        return table.prov[0].page_no if table.prov else 1
    except Exception:
        return 1


def _get_table_bbox(table) -> Optional[BoundingBox]:
    try:
        b = table.prov[0].bbox
        return BoundingBox(x1=b.l, y1=b.t, x2=b.r, y2=b.b)
    except Exception:
        return None


def _parse_table_data(table) -> tuple[list[str], list[list[str]]]:
    try:
        grid = table.data.grid
        if not grid:
            return [], []
        headers = [str(cell.text) for cell in grid[0]]
        rows = [[str(cell.text) for cell in row] for row in grid[1:]]
        return headers, rows
    except Exception:
        return [], []


def _table_to_text(headers: list[str], rows: list[list[str]]) -> str:
    lines = [" | ".join(headers)] if headers else []
    for row in rows:
        lines.append(" | ".join(row))
    return "\n".join(lines)


def _table_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    if not headers:
        return ""
    sep = "| " + " | ".join(["---"] * len(headers)) + " |"
    header_row = "| " + " | ".join(headers) + " |"
    data_rows = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_row, sep] + data_rows)
