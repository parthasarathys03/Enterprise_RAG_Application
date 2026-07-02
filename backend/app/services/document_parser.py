"""
Docling-based document parser.
Converts a document file into a ParsedDocument containing text blocks and tables.

PDF path (default):
  parse_document → parse_document_chunked (bounded memory, live progress)
                 → _parse_with_docling  (whole-doc fallback)
                 → _parse_fallback      (PyMuPDF text dump, last resort)

Non-PDF path (DOCX / PPTX / XLSX / HTML / MD):
  parse_document → _parse_non_pdf       (single Docling pass, no fitz/PyMuPDF)

Non-PDF failures propagate cleanly — never call fitz on non-PDF content.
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

# Extensions handled natively by this parser.
SUPPORTED_EXTS = {".pdf", ".docx", ".pptx", ".xlsx", ".html", ".htm", ".md"}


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
    Parse a document.  Routing is by file extension:

    .pdf → page-chunked Docling path (bounded memory + live progress):
      1. parse_document_chunked — page-chunked Docling.
      2. _parse_with_docling   — whole-document Docling (one pass).
      3. _parse_fallback       — PyMuPDF raw-text dump (last resort).

    .docx / .pptx / .xlsx / .html / .htm / .md → _parse_non_pdf:
      Single Docling pass; reuses _extract_items / _extract_tables unchanged.
      Failures propagate cleanly — never falls back to fitz for non-PDF.
    """
    path = Path(file_path)
    if not path.exists():
        raise ParsingError(path.name, "File not found")

    ext = path.suffix.lower()

    if ext != ".pdf":
        # Non-PDF: single Docling pass via the multi-format converter.
        # Let any exception bubble up — the orchestrator marks the doc failed.
        return _parse_non_pdf(path, doc_id)

    # PDF: chunked path with fallbacks.
    try:
        return parse_document_chunked(path, doc_id, prescan=prescan, on_progress=on_progress)
    except Exception as exc:
        logger.warning("Chunked parse failed for %s: %s — trying whole-doc Docling", path.name, exc)
    try:
        return _parse_with_docling(path, doc_id)
    except Exception as exc:
        logger.warning("Docling parse failed for %s: %s — using PyMuPDF fallback", path.name, exc)
        return _parse_fallback(path, doc_id)


def _resolve_do_ocr(path: Optional[Path]) -> bool:
    """OCR decision. settings.DOCLING_DO_OCR is the master switch.

    OCR is honoured whenever enabled — we do NOT skip it based on a text-layer
    probe. A doc-average "has text layer" heuristic silently dropped real tables:
    a page whose tables are baked into a rendered graphic (e.g. a designed
    newsletter) carries enough title/header text to look text-based, yet its
    table CELLS need OCR. Without it Docling returns 0×0 grids and the tables
    vanish. Correctness (every table extracted) beats the parse-time saving."""
    from app.config import settings

    return bool(settings.DOCLING_DO_OCR)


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


def _make_converter_multi():
    """Build a Docling DocumentConverter that handles PDF (with full pipeline
    options) plus DOCX / PPTX / XLSX / HTML / MD using Docling defaults.

    PDF keeps all existing options (artifacts dir, OCR, table-structure,
    image generation, scale) exactly as in _make_converter().  The other
    formats are registered with Docling's default pipeline so no extra
    configuration is needed — passing only the PDF format_options is
    sufficient; Docling accepts the remaining InputFormats without explicit
    options when they are listed in allowed_formats."""
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions

    artifacts_dir = Path(__file__).resolve().parent.parent.parent / "docling_models"
    artifacts_dir.mkdir(exist_ok=True)

    from app.config import settings
    pipeline_options = PdfPipelineOptions(
        do_ocr=settings.DOCLING_DO_OCR,
        do_table_structure=settings.DOCLING_DO_TABLE_STRUCTURE,
        artifacts_path=artifacts_dir,
        generate_picture_images=True,
        generate_table_images=True,
        images_scale=settings.DOCLING_IMAGES_SCALE,
    )
    return DocumentConverter(
        allowed_formats=[
            InputFormat.PDF,
            InputFormat.DOCX,
            InputFormat.PPTX,
            InputFormat.XLSX,
            InputFormat.HTML,
            InputFormat.MD,
        ],
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        },
    )


def _ensure_html_body(path: Path) -> Path:
    """Return a path to an HTML file guaranteed to have a <body> element.

    Docling's HTML backend calls ``soup.body.find_all(...)`` unconditionally.
    If the file has no <body> tag (fragment, XHTML, partial page) soup.body
    is None and parsing crashes with AttributeError.  We parse with
    BeautifulSoup, wrap the content if necessary, and write a fixed temp file.
    The caller is responsible for deleting the returned path when it differs
    from the original.
    """
    from bs4 import BeautifulSoup

    raw = path.read_bytes()
    soup = BeautifulSoup(raw, "html.parser")
    if soup.body is not None:
        # Already has a body — return original path, no temp needed.
        return path

    logger.debug("HTML file %s has no <body> — wrapping content before Docling parse", path.name)
    # Grab whatever is at the top level; preserve existing <html> wrapper if any.
    inner = str(soup) if soup.html is None else str(soup.html)
    wrapped = f"<html><body>{inner}</body></html>"
    tmp = tempfile.NamedTemporaryFile(suffix=".html", delete=False, mode="w", encoding="utf-8")
    tmp.write(wrapped)
    tmp.close()
    return Path(tmp.name)


def _docx_paragraph_pages(path: Path) -> list[tuple[str, int]]:
    """Return [(paragraph_text, page_number), ...] in document order for a DOCX.

    Word documents are reflowable and carry no fixed page structure, so Docling
    reports a single page. Word DOES cache its last on-screen pagination as
    ``w:lastRenderedPageBreak`` elements (written at save time) plus any explicit
    ``w:br w:type="page"`` breaks. Counting these in document order reconstructs
    the page each paragraph belongs to — matching what the user sees in Word.

    A .docx is a zip; word/document.xml is plain XML, so this needs no extra
    dependency. Returns [] on any error (fail-open → caller keeps page_count=1).
    """
    import zipfile
    from xml.etree import ElementTree as ET

    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    out: list[tuple[str, int]] = []
    try:
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml")
        root = ET.fromstring(xml)
        body = root.find(f"{W}body")
        if body is None:
            return []
        page = 1
        for p in body.iter(f"{W}p"):
            para_page: Optional[int] = None
            parts: list[str] = []
            # Walk the paragraph's descendants in document order so a break that
            # precedes the text bumps the page before the text is tagged, while a
            # break after the text only affects following paragraphs.
            for node in p.iter():
                tag = node.tag
                if tag == f"{W}t" and node.text:
                    if para_page is None:
                        para_page = page
                    parts.append(node.text)
                elif tag == f"{W}lastRenderedPageBreak":
                    page += 1
                elif tag == f"{W}br" and node.get(f"{W}type") == "page":
                    page += 1
            text = "".join(parts).strip()
            if text:
                out.append((text, para_page if para_page is not None else page))
        return out
    except Exception:
        return []


def _assign_docx_pages(text_blocks: list, para_pages: list[tuple[str, int]]) -> None:
    """Reassign TextBlock.page_number in place from the DOCX paragraph→page map.

    Docling text blocks and Word paragraphs are ~1:1 in document order. We walk
    both in order with a single forward pointer and match by normalised text
    prefix; unmatched blocks inherit the last known page (monotonic, no regress).
    Best-effort: any block that cannot be matched keeps the running page.
    """
    def _norm(s: str) -> str:
        return re.sub(r"\s+", " ", s or "").strip().lower()

    n = len(para_pages)
    j = 0
    last_page = 1
    for blk in text_blocks:
        bt = _norm(blk.text)
        if not bt:
            blk.page_number = last_page
            continue
        k = j
        while k < n:
            pt = _norm(para_pages[k][0])
            if pt and (pt[:30] == bt[:30] or pt.startswith(bt[:20]) or bt.startswith(pt[:20])):
                last_page = para_pages[k][1]
                j = k + 1
                break
            k += 1
        blk.page_number = last_page


def _parse_html_fallback(path: Path, doc_id: str) -> ParsedDocument:
    """BeautifulSoup plain-text fallback when Docling fails on HTML."""
    from bs4 import BeautifulSoup

    raw = path.read_bytes()
    soup = BeautifulSoup(raw, "html.parser")
    # Remove script/style noise.
    for tag in soup(["script", "style"]):
        tag.decompose()
    raw_text = soup.get_text(separator="\n", strip=True)
    blocks = [
        TextBlock(
            text=para,
            page_number=1,
            block_type="paragraph",
            token_count=_simple_token_count(para),
        )
        for para in raw_text.split("\n")
        if para.strip()
    ]
    return ParsedDocument(
        doc_id=doc_id,
        filename=path.name,
        raw_text=raw_text,
        text_blocks=blocks,
        tables=[],
        page_count=1,
        word_count=len(raw_text.split()),
        has_tables=False,
        has_images=False,
        image_page_numbers=[],
        images=[],
        metadata={},
    )


def _parse_non_pdf(path: Path, doc_id: str) -> ParsedDocument:
    """Single Docling pass for DOCX / PPTX / XLSX / HTML / MD.

    Reuses _extract_items() and _extract_tables() unchanged — they are
    format-agnostic helpers that operate on any Docling document object.
    Builds a ParsedDocument with the same fields as _parse_with_docling().

    Never calls fitz / PyMuPDF.  Any exception propagates to the caller
    (ingestion_orchestrator marks the job as failed at the parsing stage).

    Excel oversized-table guard: when a table has more rows than
    XLSX_MAX_ROWS_PER_SHEET, its table_metadata is annotated with
    {"oversized": True, "row_count": N} so downstream observability /
    feature 1.5 can act on it.  Data is NOT truncated.

    HTML resilience: Docling's HTML backend requires a <body> element.
    Files that lack one are preprocessed via _ensure_html_body() before
    the converter sees them.  If Docling still fails, _parse_html_fallback()
    extracts plain text via BeautifulSoup (no tables/images, but never 500s).
    """
    from app.config import settings as _settings

    ext = path.suffix.lower()
    fixed_path: Path | None = None  # temp file to clean up (HTML only)

    if ext in (".html", ".htm"):
        fixed_path = _ensure_html_body(path)
        parse_path = fixed_path
    else:
        parse_path = path

    try:
        converter = _make_converter_multi()
        doc = converter.convert(str(parse_path)).document
    except Exception as _docling_exc:
        if ext in (".html", ".htm"):
            logger.warning(
                "[%s] Docling HTML parse failed (%s) — using BeautifulSoup fallback",
                doc_id, _docling_exc,
            )
            return _parse_html_fallback(path, doc_id)
        raise
    finally:
        # Single cleanup point — covers success, HTML fallback return, and re-raise.
        if fixed_path and fixed_path != path:
            try:
                os.unlink(fixed_path)
            except OSError:
                pass

    text_blocks, raw_parts, images, image_pages = _extract_items(doc)
    tables = _extract_tables(doc)

    # Oversized-table guard: XLSX-only, non-destructive metadata flag.
    # Only meaningful for spreadsheets; DOCX/PPTX/HTML tables have no row limit.
    if ext in (".xlsx",):
        xlsx_max = _settings.XLSX_MAX_ROWS_PER_SHEET
        for tbl in tables:
            row_count = len(tbl.rows) if tbl.rows else 0
            if row_count > xlsx_max:
                if tbl.table_metadata is None:
                    tbl.table_metadata = {}
                tbl.table_metadata["oversized"] = True
                tbl.table_metadata["row_count"] = row_count
                logger.warning(
                    "[%s] Table %d has %d rows (> XLSX_MAX_ROWS_PER_SHEET=%d); flagged as oversized",
                    doc_id, tbl.table_index, row_count, xlsx_max,
                )

    raw_text = "\n\n".join(raw_parts)
    page_count = len(doc.pages) if hasattr(doc, "pages") and doc.pages else 1

    # DOCX pagination: Docling reports 1 page for reflowable Word docs. Recover
    # the real page count + per-block page numbers from Word's cached page-break
    # markers so the UI shows the true page breakdown instead of "Pg 1 only".
    if ext == ".docx":
        try:
            para_pages = _docx_paragraph_pages(path)
            if para_pages:
                max_page = max(pg for _, pg in para_pages)
                if max_page > 1:
                    _assign_docx_pages(text_blocks, para_pages)
                    page_count = max(page_count, max_page)
                    logger.info("[%s] DOCX pagination recovered: %d pages", doc_id, page_count)
        except Exception as _pp_exc:
            logger.warning("[%s] DOCX page recovery failed (non-fatal): %s", doc_id, _pp_exc)

    return ParsedDocument(
        doc_id=doc_id,
        filename=path.name,
        raw_text=raw_text,
        text_blocks=text_blocks,
        tables=tables,
        page_count=page_count,
        word_count=len(raw_text.split()),
        has_tables=len(tables) > 0,
        has_images=len(image_pages) > 0,
        image_page_numbers=sorted(image_pages),
        images=images,
        metadata=_docling_metadata(doc),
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
        # Merged-cell span detection (deferred item, table-store enterprise
        # follow-up — see table_reconstruction._grid_wellformed): captured
        # here from Docling's raw table_cells (the dense `grid` used above
        # always reports uniform row widths, so it can never itself surface
        # span info) and preserved in table_metadata for the faithfulness
        # gate and future consumers.
        span_info = _detect_merged_cells(table)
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
            table_metadata={"merged_cells": span_info} if span_info["has_merged_cells"] else {},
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


def _detect_merged_cells(table) -> dict:
    """Inspect Docling's raw ``table.data.table_cells`` (NOT the dense ``grid``
    property, which duplicates a spanned cell's text into every position it
    covers and therefore always reports uniform row widths). ``table_cells``
    retains the true ``row_span``/``col_span`` Docling's TableFormer assigned,
    so this is the only place genuine merged-cell geometry is still visible.

    Returns a small, JSON-safe summary (never raises — fail-open to "no span
    info" so a Docling version without these fields, or any parsing hiccup,
    never breaks table extraction):
      {
        "has_merged_cells": bool,
        "max_row_span": int,
        "max_col_span": int,
        "spanned_cell_count": int,
      }
    Absence of the ``table_cells``/span attributes (e.g. older Docling, or a
    non-PDF table shape) yields ``has_merged_cells: False`` rather than an
    error — callers must treat that as "unknown", not "confirmed simple".
    """
    summary = {
        "has_merged_cells": False,
        "max_row_span": 1,
        "max_col_span": 1,
        "spanned_cell_count": 0,
    }
    try:
        cells = table.data.table_cells
    except Exception:
        return summary
    if not cells:
        return summary

    spanned = 0
    max_row_span = 1
    max_col_span = 1
    for cell in cells:
        row_span = int(getattr(cell, "row_span", 1) or 1)
        col_span = int(getattr(cell, "col_span", 1) or 1)
        max_row_span = max(max_row_span, row_span)
        max_col_span = max(max_col_span, col_span)
        if row_span > 1 or col_span > 1:
            spanned += 1

    summary["has_merged_cells"] = spanned > 0
    summary["max_row_span"] = max_row_span
    summary["max_col_span"] = max_col_span
    summary["spanned_cell_count"] = spanned
    return summary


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
