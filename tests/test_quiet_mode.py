"""Quiet mode must limit OpenCV's own threads, not only the number of workers."""
import cv2
import pytest

from autosorter.core import pipeline_worker as pw
from autosorter.core.perf import SpeedMode


@pytest.mark.parametrize("mode, limited", [(SpeedMode.QUIET, True), (SpeedMode.NORMAL, False)])
def test_opencv_threads_follow_the_speed_mode(tmp_path, monkeypatch, mode, limited):
    default = cv2.getNumThreads()
    during = []
    monkeypatch.setattr(
        pw.PipelineWorker, "_run_scan_stage", lambda self, db, s: during.append(cv2.getNumThreads())
    )
    pw.PipelineWorker(tmp_path, tmp_path / "data", speed_mode=mode).run()
    assert during == [1 if limited else default]
    assert cv2.getNumThreads() == default  # restored for the rest of the app
