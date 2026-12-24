"""A photo that is not visible right now is not a deleted photo."""
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from autosorter.core.db import Database
from autosorter.core.pipeline_worker import PipelineWorker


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
