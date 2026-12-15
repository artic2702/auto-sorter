"""Tests for ExportPage, SettingsPage, and shared PageHeader consistency."""
import os
import threading
import time
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import QApplication

from autosorter.app import export_page
from autosorter.app.export_page import _friendly_export_error
from autosorter.app.main_window import MainWindow
from autosorter.app.theme import ThemeManager, get_theme_manager
from autosorter.app.widgets import PageHeader
from autosorter.core.db import Database
from autosorter.core.perf import SpeedMode


def _seed_library(tmp_path):
    photos = tmp_path / "Archive"
    data_dir = photos / ".autosorter"
    thumbs = data_dir / "thumbs"
    thumbs.mkdir(parents=True)

    t0 = thumbs / "t0.jpg"
    Image.new("RGB", (140, 140), (70, 100, 140)).save(t0)

    p0 = photos / "one.jpg"
    p1 = photos / "two.jpg"
    Image.new("RGB", (320, 240), (80, 100, 120)).save(p0)
    Image.new("RGB", (320, 240), (120, 90, 70)).save(p1)

    with Database(data_dir / "library.db") as db:
        id0 = db.upsert_image(
            str(p0), p0.stat().st_size, 1000.0,
            sha256="sha0", width=320, height=240, thumb_path=str(t0), status="processed",
        )
        id1 = db.upsert_image(
            str(p1), p1.stat().st_size, 1001.0,
            sha256="sha1", width=320, height=240, thumb_path=str(t0), status="processed",
        )
        f1 = db.insert_face(id0, 10, 10, 50, 50, 0.96, landmarks="[]", quality=0.9, thumb_path=str(t0))
        pid1 = db.insert_person("Alice", b"\x00" * 512, face_count=1, cover_face_id=f1)
        db.assign_face_to_person(f1, pid1)
        db.rename_person(pid1, "Alice")

        f2 = db.insert_face(id1, 10, 10, 50, 50, 0.95, landmarks="[]", quality=0.88, thumb_path=str(t0))
        pid2 = db.insert_person("Bob", b"\x00" * 512, face_count=1, cover_face_id=f2)
        db.assign_face_to_person(f2, pid2)
        db.rename_person(pid2, "Bob")

    return photos, data_dir, pid1, pid2


def test_export_three_steps_progress_and_toast(tmp_path):
    app = QApplication.instance() or QApplication([])
    photos_dir, _data_dir, _pid1, _pid2 = _seed_library(tmp_path)
    export_dest = tmp_path / "Exported"

    win = MainWindow()
    win.resize(1100, 760)
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    app.processEvents()

    win.navigate_to("export")
    app.processEvents()
    exp = win._pages["export"]

    assert exp._empty.isVisible() is False
    assert exp._start_btn.isEnabled() is False

    # Step 1: toggling "Selected people only" shows people picker
    assert exp._people_box.isVisible() is False
    exp._rb_selected_people.setChecked(True)
    app.processEvents()
    assert exp._people_box.isVisible() is True
    exp._rb_all_people.setChecked(True)
    app.processEvents()

    # Step 2: choose destination -> Step 3 summary updates to Ready to export N photos
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(export_dest)):
        exp._pick_dest()
    app.processEvents()
    assert exp._start_btn.isEnabled() is True
    assert "Ready to export" in exp._summary_lbl.text()
    assert export_dest.name in exp._summary_lbl.text()
    assert exp._dest_lbl.toolTip() == str(export_dest)

    # Plain-language error formatting
    assert "permissions" in _friendly_export_error("PermissionError: [Errno 13]").lower()

    # Step 3: run export worker to completion -> Open folder toast
    exp._start_export()
    deadline = time.monotonic() + 10.0
    while exp._running and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)
    app.processEvents()

    assert exp._running is False
    assert exp._start_btn.text() == "Export again"
    assert exp._footer.isVisible() is True
    assert win._toast.isVisible() is True
    assert win._toast._undo_btn.isVisible() is True
    assert win._toast._undo_btn.text() == "Open folder"
    assert "photo" in exp._summary_lbl.text() and "file(s)" not in exp._summary_lbl.text()
    assert (export_dest / "Alice").is_dir() or export_dest.exists()

    # Progress wording uses "Copying X of Y photos"
    exp._on_progress(1, 2, "ignored_raw_path.jpg")
    assert exp._progress_detail.fullText() == "Copying 1 of 2 photos"

    win.close()
    app.processEvents()


def test_settings_theme_speed_folders_and_restore_hidden_person(tmp_path, request):
    app = QApplication.instance() or QApplication([])
    photos_dir, _data_dir, pid1, _pid2 = _seed_library(tmp_path)
    tm = get_theme_manager()
    orig_pref = tm.preference

    win = MainWindow()
    orig_speed = win.speed_mode

    def _restore_preferences() -> None:
        # Runs even if an assertion below fails, so preferences are never left dirty.
        win.set_speed_mode(orig_speed)
        tm.set_preference(orig_pref)

    request.addfinalizer(_restore_preferences)
    win.resize(1100, 760)
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    win.collections_store.hide_person(pid1, "Alice", face_ids=[1])
    win._update_library_summary()

    win.navigate_to("settings")
    app.processEvents()
    sp = win._pages["settings"]

    # External theme changes sync the Settings radio buttons automatically
    tm.set_preference(ThemeManager.PREF_DARK)
    app.processEvents()
    assert sp._rb_dark.isChecked() is True
    assert sp._rb_light.isChecked() is False

    sp._rb_light.setChecked(True)
    app.processEvents()
    assert tm.preference == ThemeManager.PREF_LIGHT
    assert tm.tokens.is_dark is False

    sp._rb_dark.setChecked(True)
    app.processEvents()
    assert tm.preference == ThemeManager.PREF_DARK
    assert tm.tokens.is_dark is True

    # Speed mode toggle
    sp._rb_quiet.setChecked(True)
    app.processEvents()
    assert win.speed_mode == SpeedMode.QUIET

    sp._rb_fast.setChecked(True)
    app.processEvents()
    assert win.speed_mode == SpeedMode.FAST

    # Folder rows keep full-path tooltips
    assert sp._photo_row_w.toolTip() == str(photos_dir)

    # Hidden person listed and restorable
    assert sp._hidden_empty_lbl.isVisible() is False
    assert sp._hidden_list_lay.count() == 1
    sp._restore_person(pid1, "Alice")
    app.processEvents()
    assert len(win.collections_store.list_hidden_people()) == 0
    assert sp._hidden_empty_lbl.isVisible() is True

    # Shared PageHeader used across all content pages
    for key in ("photos", "people", "albums", "similar", "favorites", "export", "settings"):
        win.navigate_to(key)
        app.processEvents()
        page = win._pages[key]
        assert page.findChildren(PageHeader), f"{key} missing PageHeader"

    _restore_preferences()
    win.close()
    app.processEvents()


def test_export_destination_inside_photo_folder_is_rejected(tmp_path):
    """Exporting into the library would be re-scanned as duplicates, so it is refused."""
    app = QApplication.instance() or QApplication([])
    photos_dir, _data_dir, _pid1, _pid2 = _seed_library(tmp_path)
    outside = tmp_path / "Exported"
    outside.mkdir()
    inside = photos_dir / "exports_here"
    inside.mkdir()

    win = MainWindow()
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    win.navigate_to("export")
    app.processEvents()
    exp = win._pages["export"]

    with patch.object(win, "show_toast") as toast:
        for rejected in (photos_dir, inside):
            with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(rejected)):
                exp._pick_dest()
            assert exp._dest_folder is None, f"{rejected} must be refused"
        assert toast.call_count == 2
        assert toast.call_args.kwargs.get("kind") == "error"

        # A destination outside the photo folder is accepted without a warning.
        toast.reset_mock()
        with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(outside)):
            exp._pick_dest()
        assert exp._dest_folder == outside
        toast.assert_not_called()

    win.close()
    app.processEvents()


class _StubExportWorker(QThread):
    """Same public surface as ExportWorker (incl. a dict-carrying `finished` signal).

    Ignores cancel(): it models a large file copy that outlasts the cleanup timeout, because
    the real worker only checks for cancellation between files.
    """

    progress = Signal(int, int, str)
    finished = Signal(dict)
    error = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.cancelled = threading.Event()
        self.release = threading.Event()

    def cancel(self) -> None:
        self.cancelled.set()

    def run(self) -> None:
        self.release.wait(10)
        self.finished.emit({"files_copied": 0, "cancelled": True})


def test_slow_export_worker_is_retained_not_terminated_on_timeout(tmp_path):
    app = QApplication.instance() or QApplication([])
    photos_dir, _data_dir, _pid1, _pid2 = _seed_library(tmp_path)
    win = MainWindow()
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    win.navigate_to("export")
    app.processEvents()
    exp = win._pages["export"]
    exp._dest_folder = tmp_path / "Out"

    stub = _StubExportWorker()
    stub.progress.connect(exp._on_progress)
    stub.finished.connect(exp._on_finished)
    stub.error.connect(exp._on_error)
    exp._worker = stub
    exp._running = True
    stub.start()
    assert stub.isRunning()
    try:
        exp._cancel_export()
        stopped = exp._cleanup_worker(timeout_ms=50)

        assert stub.cancelled.is_set()
        assert stopped is False
        assert stub.isRunning(), "worker must not be terminated"
        assert stub in export_page._RETIRED_EXPORT_WORKERS, "running worker must stay referenced"
        assert exp._worker is None

        # A new export is refused while the old one is still stopping.
        exp._running = False
        with patch.object(win, "show_toast") as toast:
            exp._start_export()
            toast.assert_called_once()
        assert exp._worker is None

        stub.release.set()
        assert stub.wait(5000)
        export_page._prune_retired_workers()
        assert stub not in export_page._RETIRED_EXPORT_WORKERS
    finally:
        stub.release.set()
        stub.wait(5000)
        export_page._prune_retired_workers()
        win.close()
        app.processEvents()


def test_finished_export_worker_is_released_normally(tmp_path):
    """The normal path (worker already done) still releases the worker immediately."""
    app = QApplication.instance() or QApplication([])
    photos_dir, _data_dir, _pid1, _pid2 = _seed_library(tmp_path)
    win = MainWindow()
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    win.navigate_to("export")
    app.processEvents()
    exp = win._pages["export"]

    stub = _StubExportWorker()
    stub.release.set()  # finishes immediately
    stub.progress.connect(exp._on_progress)
    stub.finished.connect(exp._on_finished)
    stub.error.connect(exp._on_error)
    exp._worker = stub
    stub.start()
    assert stub.wait(5000)

    assert exp._cleanup_worker(timeout_ms=50) is True
    assert exp._worker is None
    assert stub not in export_page._RETIRED_EXPORT_WORKERS
    win.close()
    app.processEvents()


def test_window_close_defers_exit_until_slow_export_finishes(tmp_path):
    """Closing mid-export must not let the app exit (and destroy a running QThread).

    The window stays open, never terminates the worker, and closes by itself once the
    worker has genuinely finished.
    """
    app = QApplication.instance() or QApplication([])
    photos_dir, _data_dir, _pid1, _pid2 = _seed_library(tmp_path)
    win = MainWindow()
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    win.navigate_to("export")
    app.processEvents()
    exp = win._pages["export"]

    stub = _StubExportWorker()
    stub.progress.connect(exp._on_progress)
    stub.finished.connect(exp._on_finished)
    stub.error.connect(exp._on_error)
    exp._worker = stub
    exp._running = True
    stub.start()

    # Use a short cleanup timeout so the real closeEvent path runs quickly.
    real_cleanup = exp._cleanup_worker
    exp._cleanup_worker = lambda: real_cleanup(timeout_ms=50)
    try:
        win.close()
        app.processEvents()

        assert win.isVisible() is True, "close must be deferred while a worker is running"
        assert win._closing_pending is True
        assert stub.cancelled.is_set()
        assert stub.isRunning(), "worker must never be terminated"
        assert stub in export_page._RETIRED_EXPORT_WORKERS
        assert win._has_running_workers() is True

        win.close()  # a second Close click while waiting is ignored, not blocking/crashing
        app.processEvents()
        assert win.isVisible() is True and stub.isRunning()

        stub.release.set()
        assert stub.wait(5000)
        deadline = time.monotonic() + 3.0
        while win.isVisible() and time.monotonic() < deadline:
            app.processEvents()  # lets the 100 ms close-poll timer fire
            time.sleep(0.02)

        assert win.isVisible() is False, "window should close itself once the worker finished"
        assert win._closing_pending is False
        assert win._has_running_workers() is False
        assert stub not in export_page._RETIRED_EXPORT_WORKERS
    finally:
        stub.release.set()
        stub.wait(5000)
        export_page._prune_retired_workers()
        win._close_poll_timer.stop()
        win.close()
        app.processEvents()
