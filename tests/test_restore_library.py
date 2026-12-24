"""The app must reopen the library that was open last time."""
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from unittest.mock import patch

import pytest
from PySide6.QtWidgets import QApplication

from autosorter.app.app_settings import app_settings
from autosorter.app.library_lock import unlock_library
from autosorter.app.main_window import MainWindow
from autosorter.core.db import Database


@pytest.fixture(autouse=True)
def _clean():
    QApplication.instance() or QApplication([])
    app_settings().remove("library")
    yield
    app_settings().remove("library")


def _reopen() -> tuple[MainWindow, list]:
    """A fresh start of the app: (window, toast messages)."""
    win, toasts = MainWindow(), []
    with patch.object(win, "show_toast", lambda msg, **kw: toasts.append(msg)):
        win.restore_last_library()
    return win, toasts


def _unplug(folder: Path) -> Path:
    """Move folder away, closing the app's open files first (Windows refuses otherwise)."""
    unlock_library()
    for handler in list(logging.getLogger().handlers):
        if isinstance(handler, RotatingFileHandler):
            logging.getLogger().removeHandler(handler)
            handler.close()
    return folder.rename(folder.with_name("unplugged"))


def _pick_data_folder(win: MainWindow, folder: Path) -> None:
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(folder)):
        win._pick_data_folder()


def test_first_start_opens_nothing():
    win, toasts = _reopen()
    assert win.photo_folder is None and toasts == []


def test_photo_folder_is_reopened(tmp_path):
    MainWindow().set_photo_folder(tmp_path)
    win, toasts = _reopen()
    assert win.photo_folder == tmp_path
    assert win.data_folder == tmp_path / ".autosorter"
    assert toasts == []

    other = tmp_path / "other"
    other.mkdir()
    win.set_photo_folder(other)  # the default data folder still follows the photo folder
    assert win.data_folder == other / ".autosorter"


def test_custom_data_folder_is_reopened(tmp_path):
    photos, data = tmp_path / "photos", tmp_path / "data"
    photos.mkdir()
    data.mkdir()
    win = MainWindow()
    win.set_photo_folder(photos)
    _pick_data_folder(win, data)

    win, _ = _reopen()
    assert (win.photo_folder, win.data_folder) == (photos, data)


def test_unavailable_photo_folder_is_reported_and_remembered(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    MainWindow().set_photo_folder(photos)
    moved = _unplug(photos)

    win, toasts = _reopen()
    assert win.photo_folder is None
    assert len(toasts) == 1 and str(photos) in toasts[0]
    assert not photos.exists()

    moved.rename(photos)
    assert _reopen()[0].photo_folder == photos


def test_library_can_be_browsed_while_the_photo_drive_is_away(tmp_path):
    photos, data = tmp_path / "photos", tmp_path / "data"
    photos.mkdir()
    win = MainWindow()
    win.set_photo_folder(photos)
    _pick_data_folder(win, data)
    with Database(data / "library.db") as db:
        db.upsert_image(str(photos / "a.jpg"), 1, 1.0, status="processed")
    _unplug(photos)

    win, toasts = _reopen()
    assert win._library_state["total"] == 1
    assert str(photos) in toasts[0]


def test_unavailable_custom_data_folder_is_not_forgotten(tmp_path):
    photos, data = tmp_path / "photos", tmp_path / "data"
    photos.mkdir()
    data.mkdir()
    win = MainWindow()
    win.set_photo_folder(photos)
    _pick_data_folder(win, data)
    _unplug(data)

    win, toasts = _reopen()
    assert str(data) in toasts[0]
    win.set_photo_folder(photos)
    assert win.data_folder == data
    assert not (photos / ".autosorter" / "library.db").exists()
