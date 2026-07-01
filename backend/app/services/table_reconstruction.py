"""VLM-based reconstruction of Docling-extracted table crops (Task 1).

Docling's TableFormer often misses merged cells, multi-line cells, borders, and
partially-visible values. This module re-runs the multimodal VLM on each table
CROP image (passing the original image + Docling's text as OCR evidence) and, when
the VLM returns a usable structured table, makes that VLM output authoritative for
``table_store`` by mutating the ``ExtractedTable`` in place. Docling's original
``raw_text`` is preserved untouched for audit.

Fail-safe: if the VLM is unavailable, errors, or returns anything that isn't a
non-empty table, the original Docling extraction is kept unchanged — no regression.

Pure/injectable (``analyze_fn`` is passed in) so it unit-tests without a real VLM.
"""
from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"```(?:json|JSON)?|~~~|`")


def parse_vlm_table(structured_content: str) -> Optional[tuple[Optional[str], list[str], list[list[str]]]]:
    """Extract (title, headers, rows) from a VLM structured_content blob.

    Returns None when the content is not a usable table (not JSON, not a dict, or
    no data rows) — the caller keeps the original Docling extraction.
    """
    if not structured_content:
        return None
    txt = _FENCE_RE.sub("", structured_content).strip()
    try:
        data = json.loads(txt)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        return None
    norm_rows = [[str(c) for c in r] for r in rows if isinstance(r, list) and r]
    if not norm_rows:
        return None
    headers_raw = data.get("headers") or []
    headers = [str(h) for h in headers_raw] if isinstance(headers_raw, list) else []
    title = str(data.get("title") or "").strip() or None
    return title, headers, norm_rows


def rows_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """Render a pipe-delimited markdown table (header row optional)."""
    lines: list[str] = []
    if headers:
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def reconstruct_tables_with_vlm(
    parsed_doc,
    analyze_fn: Optional[Callable[[bytes, str], dict]] = None,
    max_workers: int = 1,
) -> dict[int, dict]:
    """Run the VLM on every table crop with a rendered image; mutate the matching
    ExtractedTable in place when the VLM returns a usable table.

    ``analyze_fn(png_bytes, ocr_text) -> analysis dict`` defaults to the real
    image_analysis_service.analyze_image (lazy import). Bounded-parallel via
    ``max_workers`` (>1). Returns {table_index: analysis dict} for every crop the
    VLM was run on (so callers can also enrich the image_store repo row).
    """
    targets = [t for t in getattr(parsed_doc, "tables", []) if getattr(t, "image_png_bytes", None)]
    if not targets:
        return {}

    if analyze_fn is None:
        from app.services.image_analysis_service import analyze_image as analyze_fn  # type: ignore

    def _one(t) -> tuple[int, dict]:
        try:
            return t.table_index, analyze_fn(t.image_png_bytes, t.raw_text or "")
        except Exception as exc:  # fail-safe per table
            logger.warning("table-crop VLM failed (table %s): %s", t.table_index, exc)
            return t.table_index, {}

    workers = max(1, min(int(max_workers or 1), len(targets)))
    if workers <= 1:
        results = [_one(t) for t in targets]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = [f.result() for f in as_completed([ex.submit(_one, t) for t in targets])]

    by_index = {t.table_index: t for t in targets}
    analyses: dict[int, dict] = {}
    reconstructed = 0
    for tidx, analysis in results:
        analyses[tidx] = analysis or {}
        parsed = parse_vlm_table((analysis or {}).get("structured_content", ""))
        if parsed is None:
            continue  # keep Docling extraction — no regression
        title, headers, rows = parsed
        t = by_index[tidx]
        if headers:
            t.headers = headers
        t.rows = rows
        t.markdown_text = rows_to_markdown(t.headers, rows)
        if title and not t.caption:
            t.caption = title
        reconstructed += 1

    logger.info(
        "[%s] table-crop VLM: reconstructed %d/%d crops (rest kept Docling extraction)",
        getattr(parsed_doc, "doc_id", "?"), reconstructed, len(targets),
    )
    return analyses
