import os
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from autosorter.app.main_window import MainWindow
from autosorter.core.db import Database


def _setup_mock_library(folder: Path, num_photos: int = 5, num_persons: int = 2):
    data_dir = folder / ".autosorter"
    data_dir.mkdir(parents=True, exist_ok=True)
    db_path = data_dir / "library.db"
    with Database(db_path) as db:
        for i in range(num_photos):
            img_id = db.upsert_image(
                str(folder / f"photo_{i}.jpg"),
                100,
                1.0,
                sha256=f"hash_{i}",
                thumb_path=str(data_dir / f"thumb_{i}.jpg"),
                status="processed",
            )
            face_id = db.insert_face(
                img_id,
                10,
                10,
                50,
                50,
                0.95,
                landmarks="[]",
                quality=0.9,
                thumb_path=str(data_dir / f"face_{i}.jpg"),
            )
            if i < num_persons:
                centroid = b"\x00" * 512
                pid = db.insert_person(f"Person_{i}", centroid)
                db.assign_face_to_person(face_id, pid)
    return folder, data_dir


def test_photo_folder_switch_updates_data_folder_and_labels(tmp_path):
    app = QApplication.instance() or QApplication([])

    folder_a = tmp_path / "photos_a"
    folder_a.mkdir()
    folder_b = tmp_path / "photos_b"
    folder_b.mkdir()

    window = MainWindow()
    home = window._pages["home"]

    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(folder_a)):
        window._pick_photo_folder()

    assert window._photo_folder == folder_a
    assert window._data_folder == folder_a / ".autosorter"
    assert home._folder_label.fullText() == folder_a.name
    assert home._folder_label.toolTip() == str(folder_a)
    assert home._primary_btn.text() == "Scan"

    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(folder_b)):
        window._pick_photo_folder()

    assert window._photo_folder == folder_b
    assert window._data_folder == folder_b / ".autosorter"
    assert home._folder_label.fullText() == folder_b.name
    assert home._folder_label.toolTip() == str(folder_b)
    window.close()
    app.processEvents()


def test_custom_data_folder_preserved_when_switching_photos(tmp_path):
    app = QApplication.instance() or QApplication([])

    folder_a = tmp_path / "photos_a"
    folder_a.mkdir()
    folder_b = tmp_path / "photos_b"
    folder_b.mkdir()
    custom_data = tmp_path / "custom_data"
    custom_data.mkdir()

    window = MainWindow()

    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(custom_data)):
        window._pick_data_folder()

    assert window._custom_data_folder is True
    assert window._data_folder == custom_data

    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(folder_a)):
        window._pick_photo_folder()

    assert window._photo_folder == folder_a
    assert window._data_folder == custom_data

    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(folder_b)):
        window._pick_photo_folder()

    assert window._photo_folder == folder_b
    assert window._data_folder == custom_data
    window.close()
    app.processEvents()


def test_switching_from_populated_to_empty_folder_clears_views(tmp_path):
    app = QApplication.instance() or QApplication([])

    folder_a = tmp_path / "photos_a"
    _setup_mock_library(folder_a, num_photos=4, num_persons=2)
    folder_b = tmp_path / "photos_b"
    folder_b.mkdir()

    window = MainWindow()
    window.show()
    home = window._pages["home"]

    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(folder_a)):
        window._pick_photo_folder()

    assert window.library_state["total"] == 4
    assert window.library_state["persons"] == 2
    assert window._nav_rows["photos"]._count_lbl.text() == "4"
    assert home._recent_grid.isVisible() is True

    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(folder_b)):
        window._pick_photo_folder()

    assert window.library_state == {}
    assert window._nav_rows["photos"]._count_lbl.isVisible() is False
    assert home._recent_grid.isVisible() is False
    assert home._primary_btn.text() == "Scan"
    window.close()
    app.processEvents()


def test_switching_between_two_populated_folders_updates_panels(tmp_path):
    app = QApplication.instance() or QApplication([])

    folder_a = tmp_path / "photos_a"
    _setup_mock_library(folder_a, num_photos=10, num_persons=3)

    folder_b = tmp_path / "photos_b"
    _setup_mock_library(folder_b, num_photos=4, num_persons=1)

    window = MainWindow()

    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(folder_a)):
        window._pick_photo_folder()

    assert window.library_state["total"] == 10
    assert window.library_state["persons"] == 3
    assert window.collections_store.store_path == folder_a / ".autosorter" / "collections.json"

    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(folder_b)):
        window._pick_photo_folder()

    assert window.library_state["total"] == 4
    assert window.library_state["persons"] == 1
    assert window.collections_store.store_path == folder_b / ".autosorter" / "collections.json"
    window.close()
    app.processEvents()


# ---------------------------------------------------------------------------
# Worker lifecycle (scan cancellation on close / folder switch / slow shutdown)
# ---------------------------------------------------------------------------

import threading  # noqa: E402

from PySide6.QtCore import QThread, Signal  # noqa: E402

from autosorter.app import main_window as mw_module  # noqa: E402


class _StubPipelineWorker(QThread):
    """Mimics PipelineWorker's public surface; runs until cancelled (or released)."""

    stage_changed = Signal(str, int, int)
    progress = Signal(int, int, str)
    pipeline_finished = Signal(dict)
    error = Signal(str)

    def __init__(self, honour_cancel: bool = True) -> None:
        super().__init__()
        self.cancelled = threading.Event()
        self.release = threading.Event()
        self.honour_cancel = honour_cancel

    def cancel(self) -> None:
        self.cancelled.set()

    def run(self) -> None:
        if self.honour_cancel:
            self.cancelled.wait(10)
        else:
            self.release.wait(10)  # ignores cancel(): a worker stuck in slow I/O
        self.pipeline_finished.emit({"cancelled": True})


def _attach_running_stub(window, stub) -> None:
    # Wire the stub via MainWindow's production signal-binding helper.
    window._pipeline_worker = stub
    window._connect_pipeline_worker(stub)
    window._pipeline_running = True
    stub.start()
    assert stub.isRunning()


def test_close_cancels_and_waits_for_running_scan():
    window = MainWindow()
    stub = _StubPipelineWorker()
    _attach_running_stub(window, stub)

    window.close()

    assert stub.cancelled.is_set()
    assert not stub.isRunning()
    assert window._pipeline_worker is None
    assert window._pipeline_running is False


def test_folder_switch_stops_scan_and_ignores_stale_signals(tmp_path):
    folder_a = tmp_path / "photos_a"
    folder_a.mkdir()
    window = MainWindow()
    stub = _StubPipelineWorker()
    with patch.object(window, "show_toast") as toast:
        _attach_running_stub(window, stub)
        window.set_photo_folder(folder_a)
        app = QApplication.instance()
        app.processEvents()

        assert stub.cancelled.is_set()
        assert not stub.isRunning()
        assert window._pipeline_worker is None
        assert window._pipeline_running is False
        assert window._photo_folder == folder_a
        # The dying scan's result signal must not reach the new folder's UI.
        toast.assert_not_called()
    window.close()


def test_slow_worker_is_retained_not_terminated_until_it_finishes():
    window = MainWindow()
    stub = _StubPipelineWorker(honour_cancel=False)
    _attach_running_stub(window, stub)
    try:
        stopped = window._stop_pipeline_and_wait(timeout_ms=50)

        assert stopped is False
        assert stub.isRunning(), "worker must not be terminated"
        assert stub in window._retired_workers, "running worker must stay referenced"
        assert window._pipeline_worker is None

        # A new scan is refused while the old one is still stopping.
        window._photo_folder = Path(".")
        window._data_folder = Path(".")
        with patch.object(window, "show_toast") as toast:
            window._start_pipeline()
            toast.assert_called_once()
        assert window._pipeline_worker is None

        stub.release.set()
        assert stub.wait(5000)
        mw_module._prune_retired_workers()
        assert stub not in window._retired_workers
    finally:
        stub.release.set()
        stub.wait(5000)
        mw_module._prune_retired_workers()
        window.close()


def test_slow_bulk_export_is_retained_not_terminated_until_it_finishes(tmp_path):
    from autosorter.app import photos_page as pp

    release = threading.Event()

    class _SlowExport(pp._CopyExportWorker):
        def run(self) -> None:  # ignores cancel(): a copy stuck on slow storage
            release.wait(10)

    window = MainWindow()
    page = pp.PhotosPage(window)
    worker = _SlowExport([], tmp_path)
    page._export_worker = worker
    worker.start()
    try:
        assert page.stop_export(timeout_ms=50) is False
        assert worker.isRunning(), "worker must not be terminated"
        assert worker in pp._RETIRED_EXPORT_WORKERS
        assert page._export_worker is None

        release.set()
        assert worker.wait(5000)
        pp._prune_retired_exports()
        assert worker not in pp._RETIRED_EXPORT_WORKERS
    finally:
        release.set()
        worker.wait(5000)
        pp._prune_retired_exports()
        window.close()


class _BurstWorker(QThread):
    """Emits every scan signal from its own thread, then ends (queued into the GUI thread)."""

    stage_changed = Signal(str, int, int)
    progress = Signal(int, int, str)
    pipeline_finished = Signal(dict)
    error = Signal(str)

    def cancel(self) -> None:
        pass  # finishes on its own

    def run(self) -> None:
        self.stage_changed.emit("Detecting faces", 2, 4)
        self.progress.emit(1, 2, "detail")
        self.pipeline_finished.emit({"cancelled": False, "files_new": 5, "persons_found": 2})
        self.error.emit("boom")


def test_stale_queued_scan_signals_from_old_worker_are_ignored(tmp_path):
    """Signals an old scan queued before a folder switch must not touch the new folder's UI."""
    app = QApplication.instance() or QApplication([])
    folder_a = tmp_path / "photos_a"
    folder_b = tmp_path / "photos_b"
    folder_a.mkdir()
    folder_b.mkdir()
    window = MainWindow()
    window.set_photo_folder(folder_a)

    old1 = _BurstWorker()
    old2 = _BurstWorker()
    new = _StubPipelineWorker()
    try:
        # Case 1: idle on folder_b (no new scan running after switching folders).
        window._pipeline_worker = old1
        window._connect_pipeline_worker(old1)
        window._pipeline_running = True
        old1.start()
        assert old1.wait(5000)  # all four signals are now sitting in the GUI event queue

        window.set_photo_folder(folder_b)
        assert window._pipeline_worker is None
        with patch.object(window, "show_toast") as toast, patch.object(
            window, "_update_library_summary"
        ) as summary:
            stage_before = window._current_stage_num
            app.processEvents()
            toast.assert_not_called()
            summary.assert_not_called()
            assert window._pipeline_running is False
            assert window._pipeline_worker is None
            assert window._current_stage_num == stage_before

        # Case 2: active new scan running on folder_b when an earlier scan's signals arrive.
        window.set_photo_folder(folder_a)
        window._pipeline_worker = old2
        window._connect_pipeline_worker(old2)
        window._pipeline_running = True
        old2.start()
        assert old2.wait(5000)  # all four signals are now sitting in the GUI event queue

        window.set_photo_folder(folder_b)  # stops/disconnects old2
        assert window._pipeline_worker is None

        with patch.object(window, "show_toast") as toast, patch.object(
            window, "_update_library_summary"
        ) as summary:
            _attach_running_stub(window, new)
            stage_before = window._current_stage_num

            app.processEvents()  # delivers old2's already-queued signals

            toast.assert_not_called()
            summary.assert_not_called()
            assert window._pipeline_running is True, "stale 'finished/error' must not stop the new scan"
            assert window._pipeline_worker is new
            assert window._current_stage_num == stage_before, "stale stage change was applied"

            # Positive control: the *current* worker's signals still update the UI.
            new.cancel()
            assert new.wait(5000)
            app.processEvents()
            assert window._pipeline_running is False
            toast.assert_called_once()
            summary.assert_called_once()
    finally:
        new.cancel()
        new.wait(5000)
        old1.wait(5000)
        old2.wait(5000)
        window.close()
