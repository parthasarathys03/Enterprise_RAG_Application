"""
fix_image_captions.py — Backfill caption + ocr_text for image_store rows
that have malformed data:
  - caption contains raw JSON string  e.g. '{"caption": "..."}'
  - OR caption is empty/null AND ocr_text is empty/null AND it's a real image (width > 0)

Run from backend/ with venv activated:
    python fix_image_captions.py           # dry-run (prints what it would do)
    python fix_image_captions.py --apply   # actually update the DB
"""
import sys
import logging

sys.path.insert(0, ".")
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

DRY_RUN = "--apply" not in sys.argv


def run():
    from app.config import settings
    from app.db.connection import get_db
    from app.services.supabase_storage import download_file
    from app.services.image_analysis_service import describe_image

    SELECT_SQL = """
        SELECT id, storage_path, storage_bucket, caption, ocr_text, content_type, width, height
        FROM manthan_rag_working.image_store
        WHERE
            caption LIKE '{%%'
            OR (
                (ocr_text IS NULL OR ocr_text = '')
                AND (caption IS NULL OR caption = '')
                AND width > 0
                AND content_type != 'table'
            )
        ORDER BY created_at DESC
    """

    with get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(SELECT_SQL)
            rows = cur.fetchall()

    print(f"\nFound {len(rows)} image_store rows to fix")
    if DRY_RUN:
        print("DRY RUN — pass --apply to write changes\n")

    fixed = skipped = failed = 0

    for img_id, storage_path, storage_bucket, old_caption, old_ocr, content_type, width, height in rows:
        bucket = storage_bucket or settings.SUPABASE_STORAGE_BUCKET
        print(f"\n{'─'*60}")
        print(f"  id:           {img_id}")
        print(f"  storage_path: {storage_path}")
        print(f"  size:         {width}×{height}  content_type={content_type}")
        print(f"  old caption:  {str(old_caption)[:120]!r}")
        print(f"  old ocr_text: {str(old_ocr)[:120]!r}")

        try:
            png_bytes = download_file(bucket, storage_path)
            print(f"  downloaded:   {len(png_bytes):,} bytes")
        except Exception as exc:
            print(f"  [SKIP] download failed: {exc}")
            skipped += 1
            continue

        result = describe_image(png_bytes)
        new_caption = result.get("caption", "")
        new_ocr = result.get("ocr_text", "")
        new_ct = result.get("content_type", content_type or "figure")

        print(f"  new caption:  {new_caption[:120]!r}")
        print(f"  new ocr_text: {new_ocr[:120]!r}")
        print(f"  new ct:       {new_ct}")

        if not new_caption and not new_ocr:
            print("  [SKIP] vision API returned empty — endpoint may not support images")
            skipped += 1
            continue

        if DRY_RUN:
            print("  [DRY RUN] would update")
            fixed += 1
            continue

        try:
            with get_db() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """UPDATE manthan_rag_working.image_store
                           SET caption = %s, ocr_text = %s, content_type = %s
                           WHERE id = %s""",
                        (new_caption, new_ocr, new_ct, img_id),
                    )
            print(f"  [OK] updated in DB")
            fixed += 1
        except Exception as exc:
            print(f"  [FAIL] DB update failed: {exc}")
            failed += 1

    print(f"\n{'='*60}")
    suffix = " (dry run)" if DRY_RUN else ""
    print(f"Done{suffix}: {fixed} fixed, {skipped} skipped, {failed} failed")
    if DRY_RUN and fixed:
        print("Re-run with --apply to write changes.")


if __name__ == "__main__":
    run()
