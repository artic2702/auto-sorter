"""Favorites, albums and hidden people must survive a damaged collections.json."""
import json
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from autosorter.app.collections_store import CollectionsStore
from autosorter.app.main_window import MainWindow


@pytest.fixture(autouse=True)
def _app():
    return QApplication.instance() or QApplication([])


def _row(i: int) -> dict:
    return {"id": i, "path": f"P:/{i}.jpg", "sha256": f"h{i}"}


def test_damaged_collections_file_is_kept_and_backup_restored(tmp_path):
    store = CollectionsStore(tmp_path)
    assert store.load_warning is None
    for i in range(3):
        store.set_favorite(_row(i), True)
    damaged = store.store_path.read_bytes()[:40]
    store.store_path.write_bytes(damaged)

    store = CollectionsStore(tmp_path)
    assert "previous version was restored" in store.load_warning
    assert len(store._favorites) == 2  # everything but the very last change
    assert [p.read_bytes() for p in tmp_path.glob("collections.corrupt-*.json")] == [damaged]

    store.set_favorite(_row(9), True)
    assert len(CollectionsStore(tmp_path)._favorites) == 3


def test_damaged_collections_file_without_backup_is_kept(tmp_path):
    (tmp_path / "collections.json").write_text("{broken", encoding="utf-8")
    store = CollectionsStore(tmp_path)
    assert "could not be read" in store.load_warning
    store.set_favorite(_row(1), True)
    assert [p.read_text() for p in tmp_path.glob("collections.corrupt-*.json")] == ["{broken"]


def test_collections_file_that_cannot_be_read_or_moved_is_never_overwritten(tmp_path, monkeypatch):
    CollectionsStore(tmp_path).set_favorite(_row(1), True)
    path = tmp_path / "collections.json"
    before = path.read_bytes()

    def locked(*args, **kwargs):
        raise PermissionError(13, "in use")

    with monkeypatch.context() as m:
        m.setattr(Path, "read_text", locked)
        m.setattr("autosorter.app.collections_store.os.replace", locked)
        store = CollectionsStore(tmp_path)
        store.set_favorite(_row(2), True)
    assert path.read_bytes() == before


def test_damaged_collections_file_is_reported_in_the_window(tmp_path, monkeypatch):
    data = tmp_path / ".autosorter"
    data.mkdir()
    (data / "collections.json").write_text(json.dumps([1]), encoding="utf-8")
    shown = []
    monkeypatch.setattr(MainWindow, "show_toast", lambda self, msg, **kw: shown.append(msg))
    MainWindow().set_photo_folder(tmp_path)
    assert any("could not be read" in m for m in shown)
