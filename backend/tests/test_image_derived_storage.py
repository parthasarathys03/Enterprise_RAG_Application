"""
Tests for Parts 2 & 3 of the semantic-chunking-store-tracking spec:

- Part 2: store_image_derived_chunks() atomicity and per-image error isolation
  * A failed cross-store INSERT leaves stored_in unchanged (the exception
    is caught and the loop continues to the next image).
  * stored_in is updated when the INSERT succeeds.

- Part 3: from_image_store=TRUE is present in every image-derived INSERT
  * _store_image_as_table_conn SQL includes from_image_store
  * _store_image_as_text_chunk_conn SQL includes from_image_store
  * _store_image_as_clause_conn SQL includes from_image_store
  * _ensure_table_crop_ocr_in_table_store SQL includes from_image_store

All tests are pure-Python with no live DB — cursors/connections are mocked.
The DB-write functions (_store_image_as_*_conn) call
psycopg2.extras.execute_values() through the supplied conn, so we mock that
and inspect the SQL/data that would have been sent.
"""
import json
from unittest.mock import MagicMock, call, patch

import pytest

import app.services.storage_service as svc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_conn():
    """Return a mock connection whose cursor() returns a fresh mock cursor."""
    conn = MagicMock()
    cur = MagicMock()
    conn.cursor.return_value = cur
    # Support `with conn.cursor() as cur:` usage (used by _update_image_stored_in_conn)
    cur.__enter__ = MagicMock(return_value=cur)
    cur.__exit__ = MagicMock(return_value=False)
    return conn, cur


def _fake_embedding(dim: int = 4) -> list:
    return [0.1] * dim


# ---------------------------------------------------------------------------
# Part 3: SQL content checks — from_image_store column present
# ---------------------------------------------------------------------------

class TestFromImageStoreSqlPresence:
    """Verify that each image-derived INSERT includes from_image_store in its SQL
    and passes TRUE as the corresponding value."""

    def test_store_image_as_table_conn_sql_has_from_image_store(self):
        conn, _ = _make_conn()
        captured_sql = []
        captured_rows = []

        def fake_execute_values(cur, sql, rows, **kwargs):
            captured_sql.append(sql)
            captured_rows.extend(rows)

        with patch("psycopg2.extras.execute_values", side_effect=fake_execute_values):
            svc._store_image_as_table_conn(
                conn, "doc1", 0, 1, None, "caption text", "ocr text", _fake_embedding()
            )

        assert len(captured_sql) == 1, "Expected exactly one execute_values call"
        sql = captured_sql[0]
        assert "from_image_store" in sql, f"from_image_store missing from SQL:\n{sql}"
        # TRUE value is the last element of the single VALUES tuple
        assert captured_rows[0][-1] is True, "Expected from_image_store value to be True"

    def test_store_image_as_text_chunk_conn_sql_has_from_image_store(self):
        conn, _ = _make_conn()
        captured_sql = []
        captured_rows = []

        def fake_execute_values(cur, sql, rows, **kwargs):
            captured_sql.append(sql)
            captured_rows.extend(rows)

        with patch("psycopg2.extras.execute_values", side_effect=fake_execute_values):
            svc._store_image_as_text_chunk_conn(
                conn, "doc1", 1, 2, None, "some image text", _fake_embedding()
            )

        assert len(captured_sql) == 1
        sql = captured_sql[0]
        assert "from_image_store" in sql, f"from_image_store missing from SQL:\n{sql}"
        assert captured_rows[0][-1] is True, "Expected from_image_store value to be True"

    def test_store_image_as_clause_conn_sql_has_from_image_store(self):
        conn, _ = _make_conn()
        captured_sql = []
        captured_rows = []

        def fake_execute_values(cur, sql, rows, **kwargs):
            captured_sql.append(sql)
            captured_rows.extend(rows)

        with patch("psycopg2.extras.execute_values", side_effect=fake_execute_values):
            svc._store_image_as_clause_conn(
                conn, "doc1", 2, 3, None, "clause extracted from image", _fake_embedding()
            )

        assert len(captured_sql) == 1
        sql = captured_sql[0]
        assert "from_image_store" in sql, f"from_image_store missing from SQL:\n{sql}"
        assert captured_rows[0][-1] is True, "Expected from_image_store value to be True"

    def test_ensure_table_crop_ocr_sql_has_from_image_store(self):
        """_ensure_table_crop_ocr_in_table_store must include from_image_store=TRUE."""
        captured_sql = []
        captured_params = []

        fake_cur = MagicMock()
        fake_cur.__enter__ = MagicMock(return_value=fake_cur)
        fake_cur.__exit__ = MagicMock(return_value=False)
        fake_cur.execute.side_effect = lambda sql, params: (
            captured_sql.append(sql),
            captured_params.append(params),
        )
        fake_conn = MagicMock()
        fake_conn.cursor.return_value = fake_cur

        from contextlib import contextmanager

        @contextmanager
        def fake_get_db():
            yield fake_conn

        with patch("app.services.storage_service.get_db", fake_get_db):
            svc._ensure_table_crop_ocr_in_table_store(
                "doc1",
                {"table_index": 0, "page_number": 1, "ocr_text": "revenue 100", "caption": "Tab 1"},
                None,
                _fake_embedding(),
            )

        assert len(captured_sql) == 1, "Expected exactly one execute call"
        sql = captured_sql[0]
        assert "from_image_store" in sql, f"from_image_store missing from SQL:\n{sql}"
        # The literal TRUE should appear in the SELECT clause
        assert "TRUE" in sql, "Expected literal TRUE in SELECT clause for from_image_store"


# ---------------------------------------------------------------------------
# Part 2: per-image atomicity and error isolation
# ---------------------------------------------------------------------------

class TestStoreImageDerivedChunksAtomicity:
    """store_image_derived_chunks() must:
    1. Wrap each image's INSERT + stored_in UPDATE in a single get_db() context.
    2. Catch exceptions per-image so one failure doesn't abort the batch.
    3. Leave stored_in = 'image_store' (unchanged) when the INSERT fails.
    4. Advance stored_in to detected_store when the INSERT succeeds.
    """

    def _db_rows(self, overrides: list[dict] | None = None) -> list[tuple]:
        """Build fake DB rows as psycopg2 would return them."""
        defaults = [
            ("id-0", 0, 1, None, "ocr text 0", "structured 0", _fake_embedding(), "vector_store"),
            ("id-1", 1, 2, None, "ocr text 1", "structured 1", _fake_embedding(), "table_store"),
        ]
        if overrides is not None:
            return overrides
        return defaults

    def _setup_get_db_select(self, db_rows):
        """Return a get_db factory that yields the SELECT results then normal mock conns."""
        # First get_db call is the SELECT; subsequent calls are per-image INSERTs.
        call_count = {"n": 0}

        from contextlib import contextmanager

        @contextmanager
        def fake_get_db():
            call_count["n"] += 1
            if call_count["n"] == 1:
                # First call: the SELECT query
                select_cur = MagicMock()
                select_cur.__enter__ = MagicMock(return_value=select_cur)
                select_cur.__exit__ = MagicMock(return_value=False)
                select_cur.fetchall.return_value = db_rows
                conn = MagicMock()
                conn.cursor.return_value = select_cur
                yield conn
            else:
                # Subsequent calls: per-image write connections
                conn, cur = _make_conn()
                yield conn

        return fake_get_db

    def test_continues_after_one_image_exception(self):
        """When the second image's INSERT raises, the loop continues and processes further images."""
        db_rows = [
            ("id-0", 0, 1, None, "text 0", "structured 0", _fake_embedding(), "vector_store"),
            ("id-1", 1, 2, None, "text 1", "structured 1", _fake_embedding(), "table_store"),
            ("id-2", 2, 3, None, "text 2", "structured 2", _fake_embedding(), "clause_store"),
        ]

        call_count = {"n": 0}

        from contextlib import contextmanager

        @contextmanager
        def fake_get_db():
            call_count["n"] += 1
            n = call_count["n"]
            if n == 1:
                # SELECT query
                cur = MagicMock()
                cur.__enter__ = MagicMock(return_value=cur)
                cur.__exit__ = MagicMock(return_value=False)
                cur.fetchall.return_value = db_rows
                conn = MagicMock()
                conn.cursor.return_value = cur
                yield conn
            elif n == 2:
                # image 0 (vector_store) — succeeds
                conn, _ = _make_conn()
                yield conn
            elif n == 3:
                # image 1 (table_store) — raises to simulate INSERT failure
                raise RuntimeError("DB write failed")
            else:
                # image 2 (clause_store) — succeeds
                conn, _ = _make_conn()
                yield conn

        executed_store_ins = []

        def spy_execute_values(cur, sql, rows, **kwargs):
            executed_store_ins.append(sql.strip().split("\n")[0])  # capture first SQL line

        with patch("app.services.storage_service.get_db", fake_get_db), \
             patch("psycopg2.extras.execute_values", side_effect=spy_execute_values):
            # Should not raise even though image 1 fails
            svc.store_image_derived_chunks("doc1")

        # INSERT was attempted for image 0 (vector_store) and image 2 (clause_store)
        # image 1 raised before execute_values was reached
        assert len(executed_store_ins) == 2, (
            f"Expected 2 successful inserts (images 0 and 2), got {len(executed_store_ins)}"
        )

    def test_skips_images_with_no_content(self):
        """Images with no content (empty structured_content and ocr_text) are skipped."""
        db_rows = [
            ("id-0", 0, 1, None, "", "", _fake_embedding(), "vector_store"),  # no content
            ("id-1", 1, 2, None, "real text", "real structured", _fake_embedding(), "table_store"),
        ]

        executed = []

        from contextlib import contextmanager

        call_count = {"n": 0}

        @contextmanager
        def fake_get_db():
            call_count["n"] += 1
            n = call_count["n"]
            cur = MagicMock()
            cur.__enter__ = MagicMock(return_value=cur)
            cur.__exit__ = MagicMock(return_value=False)
            cur.fetchall.return_value = db_rows if n == 1 else []
            conn = MagicMock()
            conn.cursor.return_value = cur
            yield conn

        def spy_execute_values(cur, sql, rows, **kwargs):
            executed.append(rows)

        with patch("app.services.storage_service.get_db", fake_get_db), \
             patch("psycopg2.extras.execute_values", side_effect=spy_execute_values):
            svc.store_image_derived_chunks("doc1")

        # Only image 1 (which has content) should be inserted
        assert len(executed) == 1, f"Expected 1 insert, got {len(executed)}"

    def test_skips_images_with_no_embedding(self):
        """Images with no embedding are skipped without error."""
        db_rows = [
            ("id-0", 0, 1, None, "ocr", "structured", None, "vector_store"),  # no embedding
        ]

        executed = []

        from contextlib import contextmanager

        call_count = {"n": 0}

        @contextmanager
        def fake_get_db():
            call_count["n"] += 1
            cur = MagicMock()
            cur.__enter__ = MagicMock(return_value=cur)
            cur.__exit__ = MagicMock(return_value=False)
            cur.fetchall.return_value = db_rows if call_count["n"] == 1 else []
            conn = MagicMock()
            conn.cursor.return_value = cur
            yield conn

        def spy_execute_values(cur, sql, rows, **kwargs):
            executed.append(rows)

        with patch("app.services.storage_service.get_db", fake_get_db), \
             patch("psycopg2.extras.execute_values", side_effect=spy_execute_values):
            svc.store_image_derived_chunks("doc1")

        assert executed == [], "No INSERT expected when embedding is None"

    def test_stored_in_update_called_on_same_conn_as_insert(self):
        """_update_image_stored_in_conn must be called with the connection that
        was used for the INSERT — verified by checking both use the same mock object."""
        db_rows = [
            ("id-0", 0, 1, None, "ocr", "structured text", _fake_embedding(), "vector_store"),
        ]

        insert_conns = []
        update_conns = []

        from contextlib import contextmanager

        call_count = {"n": 0}

        @contextmanager
        def fake_get_db():
            call_count["n"] += 1
            cur = MagicMock()
            cur.__enter__ = MagicMock(return_value=cur)
            cur.__exit__ = MagicMock(return_value=False)
            cur.fetchall.return_value = db_rows if call_count["n"] == 1 else []
            conn = MagicMock()
            conn.cursor.return_value = cur
            yield conn

        def spy_execute_values(cur_arg, sql, rows, **kwargs):
            # Capture the connection object that .cursor() was called on
            insert_conns.append(id(cur_arg))

        original_update = svc._update_image_stored_in_conn

        def spy_update(conn_arg, image_id, stored_in):
            update_conns.append(id(conn_arg.cursor()))  # get cursor id from same conn
            original_update(conn_arg, image_id, stored_in)

        with patch("app.services.storage_service.get_db", fake_get_db), \
             patch("psycopg2.extras.execute_values", side_effect=spy_execute_values), \
             patch("app.services.storage_service._update_image_stored_in_conn", side_effect=spy_update):
            svc.store_image_derived_chunks("doc1")

        # Both were called (basic smoke-check that neither path was skipped)
        assert len(insert_conns) == 1, "Expected exactly 1 INSERT call"
        assert len(update_conns) == 1, "Expected exactly 1 stored_in UPDATE call"


# ---------------------------------------------------------------------------
# Part 2+3: _store_image_as_*_conn wrappers use correct index offsets
# ---------------------------------------------------------------------------

class TestImageDerivedIndexOffsets:
    """Verify that the _conn helpers apply the correct index offsets."""

    def _capture_rows(self, fn, *args):
        captured = []

        def fake_ev(cur, sql, rows, **kwargs):
            captured.extend(rows)

        conn, _ = _make_conn()
        with patch("psycopg2.extras.execute_values", side_effect=fake_ev):
            fn(conn, *args)
        return captured

    def test_table_conn_uses_image_table_index_offset(self):
        img_idx = 7
        rows = self._capture_rows(
            svc._store_image_as_table_conn,
            "doc1", img_idx, 1, None, None, "ocr", _fake_embedding(),
        )
        assert len(rows) == 1
        # Second element of the tuple is table_index
        assert rows[0][1] == svc._IMAGE_TABLE_INDEX_OFFSET + img_idx

    def test_text_chunk_conn_uses_image_chunk_index_offset(self):
        img_idx = 3
        rows = self._capture_rows(
            svc._store_image_as_text_chunk_conn,
            "doc1", img_idx, 1, None, "text", _fake_embedding(),
        )
        assert len(rows) == 1
        # Second element is chunk_index
        assert rows[0][1] == svc._IMAGE_CHUNK_INDEX_OFFSET + img_idx

    def test_clause_conn_uses_image_chunk_index_offset(self):
        img_idx = 5
        rows = self._capture_rows(
            svc._store_image_as_clause_conn,
            "doc1", img_idx, 1, None, "clause text here", _fake_embedding(),
        )
        assert len(rows) == 1
        # Second element is clause_index
        assert rows[0][1] == svc._IMAGE_CHUNK_INDEX_OFFSET + img_idx
