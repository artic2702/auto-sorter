"""Faces belong to a picture: a replaced photo needs new ones, a touched-up photo keeps its names."""
import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageEnhance, ImageOps

from autosorter.core.db import Database
from autosorter.core.pipeline_worker import PipelineWorker


def _picture(seed: int) -> Image.Image:
    """Something photo-like: large soft shapes plus a little grain."""
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(0, 255, (6, 8, 3), np.uint8), (640, 480), interpolation=cv2.INTER_CUBIC)
    return Image.fromarray(np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8))


def _scan(photos: Path, data: Path) -> None:
    with Database(data / "library.db") as db:
        PipelineWorker(photos, data)._run_scan_stage(db, {"errors": 0, "files_reattached": 0})


@pytest.fixture
def scanned(tmp_path):
    """(photo path, function that saves an edit, scans, and returns (faces left, doc_score))."""
    photos, data = tmp_path / "photos", tmp_path / "data"
    photos.mkdir()
    path = photos / "a.jpg"
    _picture(1).save(path, quality=92)
    _scan(photos, data)
    with Database(data / "library.db") as db:
        image_id = db.get_image_by_path(str(path))["id"]
        person = db.insert_person("Mum", None, name_is_user_set=1)
        db.assign_face_to_person(db.insert_face(image_id, 0, 0, 9, 9, 0.9), person)
        db.update_doc_score(image_id, 0.7)

    def edit(img: Image.Image, **save) -> tuple[int, float]:
        img.save(path, **{"quality": 92, **save})
        os.utime(path, (2_000_000_000, 2_000_000_000))
        _scan(photos, data)
        with Database(data / "library.db") as db:
            assert db.get_person_by_id(person)["display_name"] == "Mum"
            return len(db.get_faces_for_image(image_id)), db.get_image_by_path(str(path))["doc_score"]

    return path, edit


@pytest.mark.parametrize("change", [
    lambda img: _picture(2),
    lambda img: img.rotate(180),
    lambda img: ImageOps.mirror(img),
    lambda img: img.crop((160, 120, 480, 360)).resize(img.size),
], ids=["replaced", "rotated", "mirrored", "cropped"])
def test_a_different_picture_of_the_same_size_is_detected_again(scanned, change):
    _path, edit = scanned
    assert edit(change(_picture(1))) == (0, 0.0)


@pytest.mark.parametrize("change, save", [
    (lambda img: img, {"exif": b"Exif\0\0II*\0\x08\0\0\0\0\0\0\0\0\0"}),
    (lambda img: img, {"quality": 40}),
    (lambda img: ImageEnhance.Brightness(img).enhance(1.3), {}),
    (lambda img: ImageEnhance.Contrast(img).enhance(0.6), {}),
    (lambda img: img.convert("L").convert("RGB"), {}),
], ids=["metadata", "resaved", "brighter", "less contrast", "black and white"])
def test_touching_up_a_photo_keeps_its_faces(scanned, change, save):
    _path, edit = scanned
    assert edit(change(_picture(1)), **save) == (1, 0.7)


def test_faces_are_kept_when_there_is_no_old_thumbnail_to_compare(scanned, tmp_path):
    _path, edit = scanned
    (tmp_path / "data" / "thumbs" / "000001.jpg").unlink()
    assert edit(_picture(2)) == (1, 0.7)
