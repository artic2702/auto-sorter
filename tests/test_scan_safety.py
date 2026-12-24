"""A photo that is not visible right now is not a deleted photo."""
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from autosorter.app.main_window import MainWindow
from autosorter.core.db import Database
from autosorter.core.pipeline_worker import PipelineWorker
from autosorter.core.scanner import scan_folder


@pytest.fixture(autouse=True)
def _app():
    return QApplication.instance() or QApplication([])


def _photo(path: Path, seed: int = 0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 255, (48, 64, 3), np.uint8)
    Image.fromarray(pixels).save(path)
    return path


def _scan_stage(photos: Path, data: Path) -> dict:
    summary = {"errors": 0, "files_reattached": 0}
    with Database(data / "library.db") as db:
        PipelineWorker(photos, data)._run_scan_stage(db, summary)
    return summary


def _statuses(data: Path) -> dict:
    with Database(data / "library.db") as db:
        return {Path(p).name: db.get_image_by_path(p)["status"] for p in db.get_all_image_paths()}


def test_restored_photo_comes_back_with_its_faces(tmp_path):
    photos, data = tmp_path / "photos", tmp_path / "data"
    a = _photo(photos / "a.jpg", 1)
    _photo(photos / "b.jpg", 2)
    _scan_stage(photos, data)
    with Database(data / "library.db") as db:
        image_id = db.get_image_by_path(str(a))["id"]
        db.insert_face(image_id, 0, 0, 9, 9, 0.9)

    shutil.move(a, tmp_path / "bin.jpg")
    assert _scan_stage(photos, data)["files_missing"] == 1
    assert _statuses(data) == {"a.jpg": "missing", "b.jpg": "processed"}

    shutil.move(tmp_path / "bin.jpg", a)
    _scan_stage(photos, data)
    assert _statuses(data) == {"a.jpg": "processed", "b.jpg": "processed"}
    with Database(data / "library.db") as db:
        assert len(db.get_faces_for_image(image_id)) == 1


def test_missing_photo_without_thumbnail_returns_as_pending(tmp_path):
    with Database(tmp_path / "t.db") as db:
        db.upsert_image("/a.jpg", 1, 1.0, status="missing")
        assert db.restore_found_images({"/a.jpg"}) == 1
        assert db.get_image_by_path("/a.jpg")["status"] == "pending"


def _run_worker(photos: Path, data: Path) -> list:
    errors: list = []
    worker = PipelineWorker(photos, data)
    worker.error.connect(errors.append)
    worker.run()
    return errors


def test_scan_of_unavailable_folder_stops_and_marks_nothing_missing(tmp_path):
    photos, data = tmp_path / "photos", tmp_path / "data"
    _photo(photos / "a.jpg")
    _scan_stage(photos, data)
    photos.rename(tmp_path / "unplugged")

    errors = _run_worker(photos, data)

    assert len(errors) == 1 and "can't be opened" in errors[0]
    assert _statuses(data) == {"a.jpg": "processed"}


def test_unavailable_folder_does_not_get_an_empty_library_in_its_place(tmp_path):
    photos = tmp_path / "photos"
    assert _run_worker(photos, photos / ".autosorter")
    assert not photos.exists()


def test_window_refuses_to_scan_unavailable_folder(tmp_path):
    photos = tmp_path / "unplugged"
    win = MainWindow()
    win._photo_folder, win._data_folder = photos, photos / ".autosorter"
    win._start_pipeline()
    assert win._pipeline_running is False
    assert not photos.exists()


def test_photos_in_unreadable_subfolder_are_not_marked_missing(tmp_path, monkeypatch):
    photos, data = tmp_path / "photos", tmp_path / "data"
    _photo(photos / "gone.jpg", 1)
    _photo(photos / "trip" / "t.jpg", 2)
    _photo(photos / "trip2" / "gone2.jpg", 3)  # name starts like the unreadable folder's
    _scan_stage(photos, data)
    (photos / "gone.jpg").unlink()
    (photos / "trip2" / "gone2.jpg").unlink()

    real_scandir = os.scandir

    def scandir(path):
        if Path(path) == photos / "trip":
            raise PermissionError(13, "denied")
        return real_scandir(path)

    monkeypatch.setattr("autosorter.core.scanner.os.scandir", scandir)
    _scan_stage(photos, data)
    assert _statuses(data) == {"gone.jpg": "missing", "t.jpg": "processed", "gone2.jpg": "missing"}


def test_scan_folder_reports_unreadable_root(tmp_path):
    with Database(tmp_path / "t.db") as db:
        result = scan_folder(tmp_path / "nope", db)
    assert result.unreadable_dirs == (str(tmp_path / "nope"),)


def test_own_thumbnails_are_not_scanned_as_photos(tmp_path):
    photos = tmp_path / "photos"
    data = photos / "my data"  # custom data folder inside the photo folder
    _photo(photos / "a.jpg")
    _photo(photos / "thumbs" / "mine.jpg", 1)  # the user's own folder of the same name still counts
    for _ in range(3):
        _scan_stage(photos, data)
    assert set(_statuses(data)) == {"a.jpg", "mine.jpg"}
