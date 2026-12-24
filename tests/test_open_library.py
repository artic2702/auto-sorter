"""Opening a library: quick while a scan is writing, and upgraded once."""
import sqlite3
import time

from autosorter.core.db import Database


def test_opening_does_not_wait_for_a_writer(tmp_path):
    path = tmp_path / "library.db"
    with Database(path) as db:
        db.upsert_image("/a.jpg", 1, 1.0)
    writer = sqlite3.connect(path)
    writer.execute("BEGIN IMMEDIATE")
    try:
        start = time.monotonic()
        with Database(path) as db:
            assert db.count_images() == 1
        assert time.monotonic() - start < 1  # used to fail after 5 seconds
    finally:
        writer.close()


def test_moved_photo_lookup_uses_the_index(tmp_path):
    with Database(tmp_path / "library.db") as db:
        plan = db._conn.execute(
            "EXPLAIN QUERY PLAN SELECT id, path FROM images "
            "WHERE sha256 = 'x' AND path != 'y' AND status = 'missing' ORDER BY id LIMIT 1"
        ).fetchall()
    assert "idx_images_sha256" in plan[0]["detail"]
