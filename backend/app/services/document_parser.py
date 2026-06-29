"""
Docling-based document parser.
Converts a PDF file into a ParsedDocument containing text blocks and tables.

Large documents are parsed in PAGE CHUNKS (see parse_document_chunked): bounded
memory, live per-page progress, and one bad chunk can't sink a 300-page job.
A whole-document Docling pass (_parse_with_docling) and a PyMuPDF text dump
(_parse_fallback) remain as ordered fallbacks.
"""
import io
import logging
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Callable, Optional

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


def parse_document(
    file_path: str,
    doc_id: str,
    on_progress: Optional[Callable[[int, int, list], None]] = None,
    prescan: Optional[list] = None,
) -> ParsedDocument:
    """
    Parse a PDF. Order of attempts (each falls back to the next on failure):
      1. parse_document_chunked — page-chunked Docling, bounded memory + live
         progress via on_progress(pages_done, total_pages, per_page_list).
      2. _parse_with_docling   — whole-document Docling (one pass).
      3. _parse_fallback       — PyMuPDF raw-text dump.
    """
    path = Path(file_path)
    if not path.exists():
        raise ParsingError(path.name, "File not found")

    try:
        return parse_document_chunked(path, doc_id, prescan=prescan, on_progress=on_progress)
    except Exception as exc:
        logger.warning("Chunked parse failed for %s: %s — trying whole-doc Docling", path.name, exc)
    try:
        return _parse_with_docling(path, doc_id)
    except Exception as exc:
        logger.warning("Docling parse failed for %s: %s — using PyMuPDF fallback", path.name, exc)
        return _parse_fallback(path, doc_id)


def _has_text_layer(path: Path, sample_pages: int = 5, min_chars_per_page: int = 100) -> bool:
    """True when the PDF already carries an extractable text layer, so OCR can
    be skipped (parses in seconds instead of ~45-90s/page on CPU).

    Samples the first `sample_pages` pages and treats the doc as text-based when
    the average extractable text clears `min_chars_per_page`. Scanned / image
    PDFs (certificates, photos) have ~no text layer → returns False → OCR runs.
    Conservative on error: returns False so we OCR rather than miss content."""
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(str(path))
        try:
            n = min(sample_pages, doc.page_count)
            if n <= 0:
                return False
            total_chars = sum(len(doc[i].get_text("text").strip()) for i in range(n))
            return (total_chars / n) >= min_chars_per_page
        finally:
            doc.close()
    except Exception as exc:
        logger.warning("Text-layer detection failed (%s) — defaulting to OCR", exc)
        return False


def _resolve_do_ocr(path: Optional[Path]) -> bool:
    """Adaptive OCR decision (enterprise default: accurate AND fast).

    settings.DOCLING_DO_OCR acts as a master switch:
      • False → never OCR (force text-layer-only, fastest).
      • True  → AUTO: OCR only documents that lack a text layer. Text PDFs parse
        in seconds; scanned PDFs still get full OCR accuracy.
    """
    from app.config import settings

    if not settings.DOCLING_DO_OCR:
        return False
    if path is not None and _has_text_layer(path):
        logger.info("%s has a text layer — skipping OCR (fast path)", path.name)
        return False
    return True


def _make_converter(do_ocr: Optional[bool] = None):
    """Build a Docling converter from settings. Models load once and the
    converter is reused across page chunks (no per-chunk 1.3 GB reload).

    do_ocr overrides the OCR setting per document (see _resolve_do_ocr)."""
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions

    # Store models locally — bypasses HF hub's symlink-based cache which
    # requires SeCreateSymbolicLinkPrivilege (WinError 1314 on Windows
    # without Developer Mode). Local path uses plain file copies instead.
    artifacts_dir = Path(__file__).resolve().parent.parent.parent / "docling_models"
    artifacts_dir.mkdir(exist_ok=True)

    from app.config import settings
    pipeline_options = PdfPipelineOptions(
        do_ocr=settings.DOCLING_DO_OCR if do_ocr is None else do_ocr,
        do_table_structure=settings.DOCLING_DO_TABLE_STRUCTURE,
        artifacts_path=artifacts_dir,
        generate_picture_images=True,
        generate_table_images=True,
        images_scale=settings.DOCLING_IMAGES_SCALE,
    )
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )


def _extract_items(doc, page_offset: int = 0, image_index_start: int = 0):
    """Pull text blocks + images out of a Docling document. page_offset shifts
    page numbers when the doc is a chunk (Docling numbers each chunk from 1).
    Returns (text_blocks, raw_parts, images, image_pages)."""
    text_blocks: list[TextBlock] = []
    raw_parts: list[str] = []
    images: list[ExtractedImage] = []
    image_pages: set[int] = set()
    current_section: Optional[str] = None
    current_level: Optional[int] = None

    block_types = {"SectionHeaderItem": "header", "TextItem": "paragraph", "ListItem": "list"}

    for item, _ in doc.iterate_items():
        item_type = type(item).__name__
        if item_type in block_types:
            if item_type == "SectionHeaderItem":
                current_section = item.text
                current_level = getattr(item, "level", 1)
            text_blocks.append(TextBlock(
                text=item.text,
                page_number=_get_page(item) + page_offset,
                block_type=block_types[item_type],
                section_title=current_section,
                section_level=current_level,
                bbox=_get_bbox(item),
                token_count=_simple_token_count(item.text),
            ))
            raw_parts.append(item.text)

        elif item_type == "PictureItem":
            pg = _get_page(item) + page_offset
            image_pages.add(pg)
            try:
                pil = item.get_image(doc)
                if pil is not None:
                    png, w, h = _pil_to_png_bytes(pil)
                    images.append(ExtractedImage(
                        image_index=image_index_start + len(images),
                        page_number=pg,
                        bbox=_get_bbox(item),
                        png_bytes=png,
                        width=w,
                        height=h,
                    ))
            except Exception as img_exc:
                logger.warning("Picture extraction failed on page %s: %s", pg, img_exc)

    return text_blocks, raw_parts, images, image_pages


def _extract_tables(doc, page_offset: int = 0, table_index_start: int = 0) -> list[ExtractedTable]:
    tables: list[ExtractedTable] = []
    for table in doc.tables:
        headers, rows = _parse_table_data(table)
        # Docling's TableFormer flags chart/figure regions (bar charts, pie
        # charts, icon clusters) as tables but extracts no cell grid → 0×0.
        # These produce empty "No table data" entries and placeholder table-crop
        # images. Skip them: their visual content is captured by the image
        # pipeline (VLM → image_store) instead. A real data table always has at
        # least a header row or a body row.
        if not headers and not rows:
            logger.info(
                "Skipping empty-grid table on page %s (no cell data — likely a chart/figure)",
                _get_table_page(table) + page_offset,
            )
            continue
        table_png = None
        try:
            tpil = table.get_image(doc)
            if tpil is not None:
                table_png, _, _ = _pil_to_png_bytes(tpil)
        except Exception:
            table_png = None
        tables.append(ExtractedTable(
            # Contiguous index even when earlier tables were skipped.
            table_index=table_index_start + len(tables),
            page_number=_get_table_page(table) + page_offset,
            headers=headers,
            rows=rows,
            caption=getattr(table, "caption", None),
            bbox=_get_table_bbox(table),
            raw_text=_table_to_text(headers, rows),
            markdown_text=_table_to_markdown(headers, rows),
            image_png_bytes=table_png,
        ))
    return tables


def _docling_metadata(doc) -> dict:
    metadata: dict = {}
    if hasattr(doc, "metadata") and doc.metadata:
        m = doc.metadata
        metadata["title"] = getattr(m, "title", None)
        metadata["author"] = getattr(m, "author", None)
        metadata["creation_date"] = str(getattr(m, "creation_date", None))
    return metadata


def _parse_with_docling(path: Path, doc_id: str) -> ParsedDocument:
    """Whole-document pass (single Docling convert). Fallback for the chunked
    path; correct but no progress and unbounded memory on huge PDFs."""
    converter = _make_converter(do_ocr=_resolve_do_ocr(path))
    doc = converter.convert(str(path)).document

    text_blocks, raw_parts, images, image_pages = _extract_items(doc)
    tables = _extract_tables(doc)
    raw_text = "\n\n".join(raw_parts)

    return ParsedDocument(
        doc_id=doc_id,
        filename=path.name,
        raw_text=raw_text,
        text_blocks=text_blocks,
        tables=tables,
        page_count=len(doc.pages) if hasattr(doc, "pages") else 1,
        word_count=len(raw_text.split()),
        has_tables=len(tables) > 0,
        has_images=len(image_pages) > 0,
        image_page_numbers=sorted(image_pages),
        images=images,
        metadata=_docling_metadata(doc),
    )


def _adaptive_chunk_size(total_pages: int) -> int:
    """Pages per Docling convert. Small docs → 1 (finest progress); large docs
    grow the chunk so we stay at ~25–40 progress updates while capping memory
    at ≤8 pages in flight. 5p→1, 50p→2, 200p→8, 1000p→8."""
    if total_pages <= 1:
        return 1
    return max(1, min(8, math.ceil(total_pages / 25)))


def _merge_pages(total: int, real: dict, prescan: Optional[list]) -> list[dict]:
    """Per-page list for the UI: real counts for finished pages (done=True),
    pre-scan estimate for pages not parsed yet (done=False)."""
    pre = {p["page"]: p for p in (prescan or [])}
    out: list[dict] = []
    for p in range(1, total + 1):
        if p in real:
            out.append({**real[p], "page": p, "done": True})
        else:
            est = pre.get(p, {})
            out.append({
                "page": p,
                "images": est.get("images", 0),
                "est_words": est.get("est_words", 0),
                "done": False,
            })
    return out


def parse_document_chunked(
    path: Path,
    doc_id: str,
    prescan: Optional[list] = None,
    on_progress: Optional[Callable[[int, int, list], None]] = None,
    chunk_size: Optional[int] = None,
) -> ParsedDocument:
    """Parse a PDF a few pages at a time. Memory stays bounded to one chunk, a
    failed chunk is skipped (not fatal), and on_progress fires after every chunk
    with (pages_done, total_pages, per_page_list) for live UI updates.

    Page numbers/indices are offset so the aggregated result is equivalent to a
    whole-document parse (caveat: a table spanning a chunk boundary splits)."""
    import fitz  # PyMuPDF — page splitting

    converter = _make_converter(do_ocr=_resolve_do_ocr(path))
    src = fitz.open(str(path))
    try:
        total = src.page_count
        if total <= 0:
            raise ParsingError(path.name, "0 pages")
        cs = chunk_size or _adaptive_chunk_size(total)

        all_blocks: list[TextBlock] = []
        all_raw: list[str] = []
        all_images: list[ExtractedImage] = []
        all_tables: list[ExtractedTable] = []
        image_pages: set[int] = set()
        real_by_page: dict[int, dict] = {}

        for start in range(0, total, cs):
            end = min(start + cs, total)  # exclusive, 0-based
            tmp = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
            tmp.close()
            chunk = fitz.open()
            try:
                chunk.insert_pdf(src, from_page=start, to_page=end - 1)
                chunk.save(tmp.name)
            finally:
                chunk.close()

            try:
                cdoc = converter.convert(tmp.name).document
                tb, rp, imgs, ip = _extract_items(cdoc, page_offset=start, image_index_start=len(all_images))
                tbls = _extract_tables(cdoc, page_offset=start, table_index_start=len(all_tables))
                all_blocks += tb
                all_raw += rp
                all_images += imgs
                all_tables += tbls
                image_pages |= ip
                # fresh per-page counts for this chunk's pages (1-based global)
                for p in range(start + 1, end + 1):
                    real_by_page[p] = {"page": p, "blocks": 0, "tables": 0, "images": 0, "est_words": 0}
                for b in tb:
                    e = real_by_page.get(b.page_number)
                    if e:
                        e["blocks"] += 1
                        e["est_words"] += b.token_count or len(b.text.split())
                for t in tbls:
                    e = real_by_page.get(t.page_number)
                    if e:
                        e["tables"] += 1
                for im in imgs:
                    e = real_by_page.get(im.page_number)
                    if e:
                        e["images"] += 1
            except Exception as ce:
                logger.warning("[%s] chunk pages %d-%d failed (skipped): %s", doc_id, start + 1, end, ce)
                for p in range(start + 1, end + 1):
                    real_by_page[p] = {"page": p, "blocks": 0, "tables": 0, "images": 0, "est_words": 0, "failed": True}
            finally:
                try:
                    os.unlink(tmp.name)
                except OSError:
                    pass

            if on_progress:
                try:
                    on_progress(end, total, _merge_pages(total, real_by_page, prescan))
                except Exception as pe:
                    logger.debug("[%s] progress callback error: %s", doc_id, pe)

        meta = {"title": src.metadata.get("title") if src.metadata else None,
                "author": src.metadata.get("author") if src.metadata else None}
    finally:
        src.close()

    raw_text = "\n\n".join(all_raw)
    return ParsedDocument(
        doc_id=doc_id,
        filename=path.name,
        raw_text=raw_text,
        text_blocks=all_blocks,
        tables=all_tables,
        page_count=total,
        word_count=len(raw_text.split()),
        has_tables=len(all_tables) > 0,
        has_images=len(image_pages) > 0,
        image_page_numbers=sorted(image_pages),
        images=all_images,
        metadata=meta,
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
