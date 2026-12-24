"""Exporting one person must not freeze the window or put copies into the library."""
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication

import autosorter.core.export as export_mod
from autosorter.app.main_window import MainWindow
from autosorter.core.db import Database

DIALOG = "PySide6.QtWidgets.QFileDialog.getExistingDirectory"


def _wait(condition, seconds=10):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.005)


@pytest.fixture
def app(tmp_path):
    """(window, people page, toasts, export folder) with the person "Mum" open."""
    QApplication.instance() or QApplication([])
    photos, out = tmp_path / "photos", tmp_path / "out"
    photos.mkdir()
    out.mkdir()
    with Database(photos / ".autosorter" / "library.db") as db:
        pid = db.insert_person("Mum", None, name_is_user_set=1)
        for name in "ab":
            src = photos / f"{name}.jpg"
            src.write_bytes(name.encode())
            image_id = db.upsert_image(str(src), 1, 1.0, status="processed")
            db.assign_face_to_person(db.insert_face(image_id, 0, 0, 9, 9, 0.9), pid)
    win = MainWindow()
    win.set_photo_folder(photos)
    win.navigate_to("people")
    page = win._pages["people"]
    with Database(photos / ".autosorter" / "library.db") as db:
        page._detail_view._person = db.get_person_by_id(pid)
    toasts = []
    win.show_toast = lambda msg, **kw: toasts.append((msg, kw))
    yield win, page, toasts, out
    page.stop_export()


def _export(page, folder: Path):
    with patch(DIALOG, return_value=str(folder)):
        page._detail_view._export_btn.click()


def test_person_is_exported_in_the_background(app, monkeypatch):
    win, page, toasts, out = app
    release, threads = threading.Event(), []
    real = export_mod.shutil.copy2

    def slow_copy(src, dst):
        threads.append(threading.current_thread())
        assert release.wait(10)
        return real(src, dst)

    monkeypatch.setattr(export_mod.shutil, "copy2", slow_copy)
    _export(page, out)  # returns at once although nothing can be copied yet
    _wait(lambda: threads)
    button = page._detail_view._export_btn
    assert not button.isEnabled()
    assert win._has_running_workers()  # closing the window waits for it

    release.set()
    _wait(lambda: page._export_worker is None)
    assert threading.main_thread() not in threads
    assert button.isEnabled() and button.text() == "Export"
    assert {p.name for p in (out / "Mum").iterdir()} == {"a.jpg", "b.jpg"}
    assert toasts[-1][0].startswith("2 photos of Mum") and toasts[-1][1]["action_text"] == "Open folder"

    _export(page, out)  # again: nothing new to copy is not "0 photos"
    _wait(lambda: page._export_worker is None)
    assert toasts[-1][0].startswith("2 photos of Mum")


def test_photos_that_could_not_be_copied_are_reported(app, monkeypatch):
    _win, page, toasts, out = app
    real = export_mod.shutil.copy2

    def copy2(src, dst):
        if src.endswith("a.jpg"):
            raise PermissionError(13, "in use")
        return real(src, dst)

    monkeypatch.setattr(export_mod.shutil, "copy2", copy2)
    _export(page, out)
    _wait(lambda: page._export_worker is None)
    assert "1 of 2 photos of Mum" in toasts[-1][0] and toasts[-1][1]["kind"] == "error"


def test_failed_export_can_be_started_again(app, monkeypatch):
    _win, page, toasts, out = app

    def disk_full(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(export_mod.shutil, "copy2", disk_full)
    _export(page, out)
    _wait(lambda: page._export_worker is None)
    assert "disk space" in toasts[-1][0]
    assert page._detail_view._export_btn.isEnabled()


def test_destination_inside_the_library_is_refused(app):
    win, page, toasts, _out = app
    inside = win.photo_folder / "export"
    inside.mkdir()
    _export(page, inside)
    assert page._export_worker is None
    assert "outside your photo folder" in toasts[-1][0]

    win.navigate_to("photos")  # exporting selected photos uses the same check
    photos_page = win._pages["photos"]
    photos_page._grid.selected_rows = lambda: [{"path": str(win.photo_folder / "a.jpg")}]
    with patch(DIALOG, return_value=str(inside)):
        photos_page._on_bulk_export()
    assert photos_page._export_worker is None
    assert list(inside.iterdir()) == []
