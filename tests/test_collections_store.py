"""Favorites, albums and hidden people: shared by all windows, and imported safely from the
collections.json of earlier versions."""
import json
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from autosorter.app.main_window import MainWindow
from autosorter.core.collections_store import CollectionsStore
from autosorter.core.db import Database


def _row(i: int) -> dict:
    return {"id": i, "path": f"P:/{i}.jpg", "sha256": f"h{i}"}


ROWS = [_row(i) for i in range(6)]


def _old_json(*favorites: int) -> str:
    """A file as earlier versions wrote it."""
    def items(*ids):
        return {f"sha256:h{i}": {"sha256": f"h{i}", "path": f"P:/{i}.jpg"} for i in ids}

    return json.dumps({
        "version": 1,
        "next_album_seq": 5,
        "favorites": {**items(*favorites), "path:p:\\5.jpg": {"sha256": "", "path": "P:/5.jpg"}},
        "albums": {
            "album_4": {"id": "album_4", "name": "Trip", "items": items(1, 2)},
            "album_2": {"id": "album_2", "name": "Empty", "items": {}},
        },
        "hidden_people": {"7": {"person_id": 7, "display_name": "Ex", "face_ids": [1, 2, 3]}},
    })


def _ids(rows) -> list:
    return [r["id"] for r in rows]


def test_two_windows_do_not_overwrite_each_other(tmp_path):
    """The photo viewer opened from People has a store of its own."""
    main, viewer = CollectionsStore(tmp_path), CollectionsStore(tmp_path)
    viewer.set_favorite(_row(1), True)
    main.set_favorite(_row(2), True)
    assert _ids(main.resolve_favorites(ROWS)) == _ids(viewer.resolve_favorites(ROWS)) == [1, 2]


def test_favorites(tmp_path):
    store = CollectionsStore(tmp_path)
    assert store.favorite_count() == 0 and not store.is_favorite(_row(1))
    assert not (tmp_path / "library.db").exists()  # looking does not create a library

    assert store.add_favorites([_row(3), _row(1), _row(3)]) == 2
    assert _ids(store.resolve_favorites(ROWS)) == [3, 1]
    assert store.all_favorites([_row(1), _row(3)]) and not store.all_favorites([_row(1), _row(2)])
    assert store.toggle_favorite(_row(3)) is False
    assert store.favorite_count() == 1

    # Photos without a hash are only recognised by their path
    unhashed = [{"id": i, "path": f"P:/new{i}.jpg", "sha256": None} for i in (8, 9)]
    store.set_favorite(unhashed[0], True)
    assert store.is_favorite(unhashed[0]) and not store.is_favorite(unhashed[1])
    assert store.remove_favorites(unhashed) == 1


def test_photo_is_recognised_after_a_move_and_then_an_edit(tmp_path):
    store = CollectionsStore(tmp_path)
    store.set_favorite(_row(1), True)
    moved = {"id": 1, "path": "Q:/sub/1.jpg", "sha256": "h1"}
    assert store.resolve_favorites([moved]) == [moved]
    assert store.is_favorite({**moved, "sha256": "edited"})
    assert store.resolve_favorites([{**moved, "status": "missing"}]) == []


def test_undo_brings_an_album_back_unchanged(tmp_path):
    store = CollectionsStore(tmp_path)
    first = store.create_album("Trip", [_row(2), _row(1)])
    store.create_album("Other")
    backup = store.delete_album(first)
    assert store.delete_album(first) is None
    assert store.add_to_album(first, [_row(1)]) == 0
    assert store.create_album("Newer") != first  # its number stays free for Undo
    store.restore_album(backup)
    assert [a["name"] for a in store.list_albums()] == ["Trip", "Other", "Newer"]
    assert _ids(store.resolve_album_photos(first, ROWS)) == [2, 1]
    assert store.remove_from_album(first, ROWS) == 2


def test_regrouped_hidden_person_stays_hidden_under_the_new_id(tmp_path):
    store = CollectionsStore(tmp_path)
    store.hide_person(1, "Ex", {1, 2, 3, 4})
    people = [{"id": 8}, {"id": 9}]
    assert store.filter_visible_persons(people, {8: {1, 2, 3, 5}, 9: {6}}) == ([{"id": 9}], 1)
    assert [h["person_id"] for h in store.list_hidden_people()] == [8]
    store.unhide_person(8)
    assert store.filter_visible_persons(people, {8: {1, 2, 3, 5}, 9: {6}}) == (people, 0)


def test_old_file_is_imported_once_and_kept(tmp_path):
    old = tmp_path / "collections.json"
    old.write_text(_old_json(3, 1), encoding="utf-8")
    before = old.read_bytes()

    store = CollectionsStore(tmp_path)
    assert store.load_warning is None
    assert _ids(store.resolve_favorites(ROWS)) == [3, 1, 5]
    assert [(a["name"], a["count"]) for a in store.list_albums()] == [("Trip", 2), ("Empty", 0)]
    assert _ids(store.resolve_album_photos(store.list_albums()[0]["id"], ROWS)) == [1, 2]
    assert store.is_person_hidden(7) and store.is_person_hidden(20, {1, 2, 3})

    store.remove_favorites(ROWS)
    assert CollectionsStore(tmp_path).favorite_count() == 0  # not imported a second time
    assert old.read_bytes() == before


def test_damaged_old_file_is_replaced_by_its_backup(tmp_path):
    (tmp_path / "collections.json").write_text(_old_json(3, 1)[:40], encoding="utf-8")
    (tmp_path / "collections.json.bak").write_text(_old_json(3), encoding="utf-8")
    store = CollectionsStore(tmp_path)
    assert "previous version was restored" in store.load_warning
    assert _ids(store.resolve_favorites(ROWS)) == [3, 5]
    assert CollectionsStore(tmp_path).load_warning is None


@pytest.mark.parametrize("content", ["{broken", "[1]", '{"favorites": {"a": 1}}'])
def test_damaged_old_file_without_backup_is_reported_once_and_kept(tmp_path, content):
    old = tmp_path / "collections.json"
    old.write_text(content, encoding="utf-8")
    assert "could not be read" in CollectionsStore(tmp_path).load_warning
    assert CollectionsStore(tmp_path).load_warning is None
    assert old.read_text(encoding="utf-8") == content


def test_old_file_in_use_is_imported_at_the_next_start(tmp_path, monkeypatch):
    (tmp_path / "collections.json").write_text(_old_json(3), encoding="utf-8")

    def locked(*args, **kwargs):
        raise PermissionError(13, "in use")

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", locked)
        store = CollectionsStore(tmp_path)
    assert "Restart" in store.load_warning
    store.set_favorite(_row(2), True)
    store.create_album("Made meanwhile")

    store = CollectionsStore(tmp_path)
    assert _ids(store.resolve_favorites(ROWS)) == [2, 3, 5]
    assert [a["name"] for a in store.list_albums()] == ["Made meanwhile", "Trip", "Empty"]


def test_interrupted_import_leaves_nothing_behind(tmp_path, monkeypatch):
    (tmp_path / "collections.json").write_text(_old_json(3), encoding="utf-8")

    def crash(*args):
        raise RuntimeError("stopped halfway")

    with monkeypatch.context() as m:
        m.setattr(CollectionsStore, "_insert_hidden", crash)  # the last part of the import
        assert "Restart" in CollectionsStore(tmp_path).load_warning
    with Database(tmp_path / "library.db") as db:
        assert db._conn.execute("SELECT COUNT(*) FROM album_photos").fetchone()[0] == 0
    store = CollectionsStore(tmp_path)
    assert store.favorite_count() == 2 and len(store.list_albums()) == 2


def test_import_into_a_library_of_an_earlier_version(tmp_path):
    with Database(tmp_path / "library.db") as db:
        image_id = db.upsert_image("P:/3.jpg", 1, 1.0, sha256="h3", thumb_path="t.jpg", status="processed")
        for table in ("albums", "album_photos", "hidden_people"):
            db._conn.execute(f"DROP TABLE {table}")
        db._conn.execute("PRAGMA user_version = 4")
    (tmp_path / "collections.json").write_text(_old_json(3), encoding="utf-8")
    store = CollectionsStore(tmp_path)
    with Database(tmp_path / "library.db") as db:
        assert _ids(store.resolve_favorites(db.get_all_images_with_thumbs())) == [image_id]


def test_damaged_old_file_is_reported_in_the_window(tmp_path, monkeypatch):
    QApplication.instance() or QApplication([])
    data = tmp_path / ".autosorter"
    data.mkdir()
    (data / "collections.json").write_text(json.dumps([1]), encoding="utf-8")
    shown = []
    monkeypatch.setattr(MainWindow, "show_toast", lambda self, msg, **kw: shown.append(msg))
    MainWindow().set_photo_folder(tmp_path)
    assert any("could not be read" in m for m in shown)
