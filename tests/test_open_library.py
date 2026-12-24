"""Opening a library: quick, and upgraded once."""
from autosorter.core.db import Database


def test_moved_photo_lookup_uses_the_index(tmp_path):
    with Database(tmp_path / "library.db") as db:
        plan = db._conn.execute(
            "EXPLAIN QUERY PLAN SELECT id, path FROM images "
            "WHERE sha256 = 'x' AND path != 'y' AND status = 'missing' ORDER BY id LIMIT 1"
        ).fetchall()
    assert "idx_images_sha256" in plan[0]["detail"]
