"""Sorting by newest needs the date each photo was taken."""
import os
from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image

from autosorter.core.db import Database
from autosorter.core.pipeline_worker import PipelineWorker
from autosorter.core.thumbnailer import read_taken_at

MTIME = datetime(2020, 1, 2, 3, 4, 5).timestamp()
FILE_DATE = "2020-01-02 03:04:05"


def _photo(path: Path, original=None, digitized=None) -> str:
    img = Image.new("RGB", (32, 24), (10, 20, 30))
    exif = Image.Exif()
    ifd = exif.get_ifd(0x8769)
    if original:
        ifd[36867] = original
    if digitized:
        ifd[36868] = digitized
    img.save(path, exif=exif)
    os.utime(path, (MTIME, MTIME))
    return str(path)


@pytest.mark.parametrize("original, digitized, expected", [
    ("2024:05:01 13:22:05", "2025:01:01 00:00:00", "2024-05-01 13:22:05"),
    (None, "2023:02:03 04:05:06", "2023-02-03 04:05:06"),
    ("0000:00:00 00:00:00", None, FILE_DATE),
    ("    :  :     :  :  ", None, FILE_DATE),
    (None, None, FILE_DATE),
])
def test_read_taken_at(tmp_path, original, digitized, expected):
    assert read_taken_at(_photo(tmp_path / "a.jpg", original, digitized), MTIME) == expected


def test_heic_dates_are_read(tmp_path):
    pytest.importorskip("pillow_heif")
    path = _photo(tmp_path / "a.heic", "2024:05:01 13:22:05")
    assert read_taken_at(path, MTIME) == "2024-05-01 13:22:05"


def test_unreadable_metadata_and_missing_files(tmp_path):
    broken = tmp_path / "a.cr3"
    broken.write_bytes(b"not an image")
    assert read_taken_at(str(broken), MTIME) == FILE_DATE
    assert read_taken_at(str(tmp_path / "gone.jpg"), MTIME) is None


def _scan(photos: Path, data: Path) -> dict:
    with Database(data / "library.db") as db:
        PipelineWorker(photos, data)._run_scan_stage(db, {"errors": 0, "files_reattached": 0})
        return {Path(r["path"]).name: r["taken_at"] for r in db.get_all_images_with_thumbs()}


def test_scan_fills_dates_for_new_old_and_replaced_photos(tmp_path):
    photos, data = tmp_path / "photos", tmp_path / "data"
    photos.mkdir()
    _photo(photos / "a.jpg", "2024:05:01 13:22:05")
    _photo(photos / "b.jpg", "2021:01:01 00:00:00")
    expected = {"a.jpg": "2024-05-01 13:22:05", "b.jpg": "2021-01-01 00:00:00"}
    assert _scan(photos, data) == expected

    with Database(data / "library.db") as db:  # a library from before dates were read
        db._conn.execute("UPDATE images SET taken_at = NULL")
        db._conn.commit()
    assert _scan(photos, data) == expected

    _photo(photos / "b.jpg", "2025:01:01 00:00:00")
    os.utime(photos / "b.jpg", (MTIME + 60, MTIME + 60))
    assert _scan(photos, data) == {**expected, "b.jpg": "2025-01-01 00:00:00"}
