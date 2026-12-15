"""tools/benchmark.py must collect the pipeline summary through ``pipeline_finished``."""
import importlib.util
from pathlib import Path

from autosorter.core.perf import SpeedMode

_BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "tools" / "benchmark.py"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("autosorter_benchmark_tool", _BENCHMARK_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeSignal:
    def __init__(self) -> None:
        self._slots = []

    def connect(self, slot) -> None:
        self._slots.append(slot)

    def emit(self, *args) -> None:
        for slot in self._slots:
            slot(*args)


class _FakePipelineWorker:
    """Has pipeline_finished/error but, deliberately, no usable `finished` payload signal."""

    def __init__(self, photo_folder, data_folder, speed_mode) -> None:
        self.pipeline_finished = _FakeSignal()
        self.error = _FakeSignal()

    def run(self) -> None:
        self.pipeline_finished.emit({"faces_detected": 7, "peak_rss_mb": 123.4})


def test_run_single_benchmark_reads_summary_from_pipeline_finished(tmp_path, monkeypatch):
    bench = _load_benchmark_module()
    monkeypatch.setattr(bench, "PipelineWorker", _FakePipelineWorker)

    result = bench.run_single_benchmark(tmp_path, SpeedMode.QUIET, image_count=2)

    assert result["faces_found"] == 7
    assert result["peak_rss_mb"] == 123.4
    assert result["images"] == 2
