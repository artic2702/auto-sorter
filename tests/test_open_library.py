"""Opening a library: quick while a scan is writing, upgraded once, and usable after a move."""
import shutil
import sqlite3
import time
from pathlib import Path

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


def _library(data: Path) -> tuple[int, int]:
    """A library with one photo and one face, with real thumbnail files."""
    paths = [data / "thumbs" / "000001.jpg", data / "face_thumbs" / "face_000001.jpg"]
    for p in paths:
        p.parent.mkdir(parents=True)
        p.write_bytes(p.name.encode())
    with Database(data / "library.db") as db:
        image_id = db.upsert_image("/a.jpg", 1, 1.0, status="processed")
        db.update_thumb(image_id, str(paths[0]), 9, 9)
        face_id = db.insert_face(image_id, 0, 0, 9, 9, 0.9)
        db.set_face_thumb(face_id, str(paths[1]))
    return image_id, face_id


def _thumbs(data: Path) -> list[Path]:
    with Database(data / "library.db") as db:
        return [
            Path(db.get_image_by_path("/a.jpg")["thumb_path"]),
            Path(db.get_faces_for_image(1)[0]["thumb_path"]),
        ]


def test_thumbnails_are_found_after_the_library_was_moved(tmp_path):
    # Folders called "thumbs" on the way there must not confuse it
    old, new = tmp_path / "thumbs" / "old", tmp_path / "face_thumbs" / "new"
    _library(old)
    new.parent.mkdir()
    shutil.move(old, new)
    assert _thumbs(new) == [new / "thumbs/000001.jpg", new / "face_thumbs/face_000001.jpg"]
    assert all(p.is_file() for p in _thumbs(new))


def test_library_moved_before_this_version_is_repaired(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    _library(old)
    with Database(old / "library.db") as db:  # older versions did not record the folder
        db._conn.execute("DELETE FROM meta WHERE key = 'data_folder'")
        db._conn.commit()
    shutil.move(old, new)
    assert all(p.is_file() for p in _thumbs(new))


def test_missing_thumbnail_paths_stay_empty_when_moved(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    with Database(old / "library.db") as db:
        db.upsert_image("/a.jpg", 1, 1.0)
    shutil.move(old, new)
    with Database(new / "library.db") as db:
        assert db.get_image_by_path("/a.jpg")["thumb_path"] is None
