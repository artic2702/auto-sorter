"""Counts shown during a scan must be right without loading the whole library on the UI thread."""
import pytest
from PySide6.QtWidgets import QApplication

from autosorter.app.main_window import MainWindow
from autosorter.core.db import Database


def _face(db, image_id, person_id=None, embedding=b"x"):
    face_id = db.insert_face(image_id, 0, 0, 9, 9, 0.9)
    if embedding:
        db.update_embedding(face_id, embedding)
    if person_id:
        db.assign_face_to_person(face_id, person_id)


def test_count_smart_albums_matches_the_albums(tmp_path):
    with Database(tmp_path / "t.db") as db:
        def check(expected):
            albums = (db.get_group_photos(), db.get_unknown_faces(), db.get_text_and_docs())
            assert db.count_smart_albums() == sum(bool(a) for a in albums) == expected

        check(0)
        a = db.upsert_image("/a.jpg", 1, 1.0, status="processed")
        gone = db.upsert_image("/gone.jpg", 1, 1.0, status="missing")
        p, q = db.insert_person("P", None), db.insert_person("Q", None)
        _face(db, a, p)
        _face(db, a, p)  # the same person twice is not a group photo
        _face(db, a, embedding=None)
        for person in (p, q, None):
            _face(db, gone, person)  # missing photos do not count
        db.update_doc_score(gone, 0.9)
        check(0)
        _face(db, a, q)
        check(1)
        _face(db, a)
        check(2)
        db.update_doc_score(a, 0.5)
        check(3)


@pytest.fixture
def window(tmp_path):
    QApplication.instance() or QApplication([])
    with Database(tmp_path / ".autosorter" / "library.db") as db:
        image_id = db.upsert_image("/a.jpg", 1, 1.0, status="processed")
        db.update_thumb(image_id, "t.jpg", 9, 9)
        _face(db, image_id, db.insert_person("P", None))
        _face(db, image_id)
    win = MainWindow()
    win.set_photo_folder(tmp_path)
    win.collections_store.set_favorite({"path": "/a.jpg", "sha256": None}, True)
    win.collections_store.create_album("Mine", [])
    win._update_library_summary()
    return win


def _shown(win):
    return {k: win._nav_rows[k]._count_lbl.text() for k in ("photos", "people", "albums", "favorites")}


def test_live_refresh_is_cheap_and_keeps_all_counts(window, monkeypatch):
    before = _shown(window)
    assert before == {"photos": "1", "people": "1", "albums": "2", "favorites": "1"}

    def too_slow(*args):
        raise AssertionError("loads every row on the UI thread")

    for name in ("get_all_images_with_thumbs", "get_unknown_faces", "get_group_photos"):
        monkeypatch.setattr(Database, name, too_slow)
    with Database(window.data_folder / "library.db") as db:
        db.upsert_image("/b.jpg", 1, 1.0, status="processed")
    window._refresh_live_counts(force=True)
    assert _shown(window) == {**before, "photos": "2"}
