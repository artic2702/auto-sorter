"""Faster scanning must give the same results as reading everything one by one."""
from pathlib import Path

import autosorter.core.pipeline_worker as pw
from autosorter.core import scanner
from autosorter.core.db import Database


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
