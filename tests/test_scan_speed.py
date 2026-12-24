"""Faster scanning must give the same results as reading everything one by one."""
import shutil
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

import autosorter.core.pipeline_worker as pw
from autosorter.core import scanner
from autosorter.core.bounded import run_bounded
from autosorter.core.db import Database
from autosorter.core.thumbnailer import _read_image_safe, generate_thumbnail


def _picture(width, height, seed=1) -> Image.Image:
    small = np.random.default_rng(seed).integers(0, 255, (6, 8, 3), np.uint8)
    return Image.fromarray(cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC))


def _scan(photos: Path, data: Path) -> dict:
    summary = {"errors": 0, "files_reattached": 0}
    with Database(data / "library.db") as db:
        pw.PipelineWorker(photos, data)._run_scan_stage(db, summary)
    return summary


@pytest.mark.parametrize("orientation", [1, 3, 6, 8])
@pytest.mark.parametrize("name", ["a.jpg", "a.png", "a.webp"])
def test_dimensions_and_thumbnail_match_the_full_photo(tmp_path, name, orientation):
    path = tmp_path / name
    exif = Image.Exif()
    exif[0x0112] = orientation
    _picture(3000, 2001).save(path, exif=exif)
    full = _read_image_safe(str(path))

    thumb_path, width, height = generate_thumbnail(str(path), tmp_path / "thumbs", 1)

    assert (height, width) == full.shape[:2]  # face boxes are stored in these coordinates
    thumb = cv2.imread(thumb_path)
    assert max(thumb.shape) == 256
    expected = cv2.resize(full, (thumb.shape[1], thumb.shape[0]), interpolation=cv2.INTER_AREA)
    assert np.abs(thumb.astype(int) - expected).mean() < 6


def test_small_photos_and_damaged_files(tmp_path):
    _picture(40, 30).save(tmp_path / "small.jpg")
    assert generate_thumbnail(str(tmp_path / "small.jpg"), tmp_path / "t", 1)[1:] == (40, 30)
    (tmp_path / "bad.jpg").write_bytes(b"\xff\xd8 nope")
    assert generate_thumbnail(str(tmp_path / "bad.jpg"), tmp_path / "t", 2) is None


def test_moved_photos_are_recognised_and_extra_copies_are_new(tmp_path):
    photos, data = tmp_path / "photos", tmp_path / "data"
    photos.mkdir()
    for k in range(4):
        _picture(400, 300, k).save(photos / f"{k}.jpg")
    (photos / "bad.jpg").write_bytes(b"nope")
    assert _scan(photos, data)["errors"] == 1
    with Database(data / "library.db") as db:
        old_id = db.get_image_by_path(str(photos / "0.jpg"))["id"]
        db.insert_face(old_id, 0, 0, 9, 9, 0.9)

    (photos / "new").mkdir()
    shutil.move(photos / "0.jpg", photos / "new" / "x.jpg")
    shutil.copy(photos / "new" / "x.jpg", photos / "new" / "y.jpg")
    assert _scan(photos, data)["files_reattached"] == 1

    with Database(data / "library.db") as db:
        rows = {n: db.get_image_by_path(str(photos / "new" / n)) for n in ("x.jpg", "y.jpg")}
        assert {r["status"] for r in rows.values()} == {"processed"}
        assert all(Path(r["thumb_path"]).is_file() for r in rows.values())
        assert sorted(len(db.get_faces_for_image(r["id"])) for r in rows.values()) == [0, 1]
        assert db.count_images(status="missing") == 0


def test_library_is_only_written_by_the_scan_thread(tmp_path, monkeypatch):
    photos = tmp_path / "photos"
    photos.mkdir()
    for k in range(6):
        _picture(400, 300, k).save(photos / f"{k}.jpg")
    writers, readers = set(), set()
    real_update, real_hash = Database.update_thumb, pw.compute_sha256
    monkeypatch.setattr(Database, "update_thumb", lambda *a, **k: (
        writers.add(threading.current_thread()), real_update(*a, **k))[1])
    monkeypatch.setattr(pw, "compute_sha256", lambda p: (
        readers.add(threading.current_thread()), real_hash(p))[1])
    _scan(photos, tmp_path / "data")
    assert writers == {threading.current_thread()}
    assert threading.current_thread() not in readers


def test_files_found_before_cancelling_are_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(scanner, "_SAVE_EVERY", 4)
    photos = tmp_path / "photos"
    photos.mkdir()
    for k in range(20):
        (photos / f"{k}.jpg").write_bytes(b"x")
    checks = iter(range(1000))
    with Database(tmp_path / "t.db") as db:
        result = scanner.scan_folder(photos, db, cancel_check=lambda: next(checks) > 10)
        assert 4 < result.new < 20
        assert db.count_images() == result.new


def test_progress_is_not_reported_for_every_file(tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    for k in range(300):
        (photos / f"{k}.jpg").write_bytes(b"x")
    worker, seen = pw.PipelineWorker(photos, tmp_path / "data"), []
    worker.progress.connect(lambda done, total, text: seen.append(text))
    with Database(tmp_path / "data" / "library.db") as db:
        worker._run_scan_stage(db, {"errors": 0, "files_reattached": 0})
    assert 1 <= sum(t.startswith("Discovering") for t in seen) < 30


def test_fewer_items_are_pending_while_overloaded():
    from concurrent.futures import ThreadPoolExecutor

    lock, active, peak = threading.Lock(), [0], [0]
    gate = threading.Event()

    def work(_):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        gate.wait(0.01)
        with lock:
            active[0] -= 1

    with ThreadPoolExecutor(8) as ex:
        done = list(run_bounded(ex, range(30), work, max_inflight=8, is_overloaded=lambda: True))
    assert len(done) == 30 and peak[0] <= 2
