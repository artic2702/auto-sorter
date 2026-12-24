"""Two running copies of the app must not use the same library."""
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from autosorter.app.library_lock import lock_library, unlock_library
from autosorter.app.main_window import MainWindow

OTHER_APP = """
import sys, pathlib
from autosorter.app.library_lock import lock_library
print(lock_library(pathlib.Path(sys.argv[1])), flush=True)
sys.stdin.read()
"""


@pytest.fixture
def other_app():
    """Start other_app(data_folder): a second process that has the library open."""
    started = []

    def start(folder: Path) -> subprocess.Popen:
        folder.mkdir(parents=True, exist_ok=True)
        root = Path(__file__).parent.parent
        proc = subprocess.Popen(
            # The real interpreter: a venv's python.exe is only a launcher for it
            [sys._base_executable, "-c", OTHER_APP, str(folder)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            env={**os.environ, "PYTHONPATH": os.pathsep.join([str(root), *sys.path])},
        )
        started.append(proc)
        assert proc.stdout.readline().strip() == "True"
        return proc

    yield start
    unlock_library()
    for proc in started:
        proc.kill()
        proc.communicate()


@pytest.fixture
def window():
    QApplication.instance() or QApplication([])
    win = MainWindow()
    win.toasts = []
    win.show_toast = lambda msg, **kw: win.toasts.append(msg)
    return win


def test_library_open_in_another_process_is_refused(tmp_path, other_app, window):
    mine, theirs = tmp_path / "mine", tmp_path / "theirs"
    mine.mkdir()
    window.set_photo_folder(mine)
    proc = other_app(theirs / ".autosorter")

    window.set_photo_folder(theirs)
    assert "already open" in window.toasts[-1]
    assert window.photo_folder == mine  # and the current library stays usable
    assert window._settings.value("library/photo_folder") == str(mine)

    proc.kill()  # a crash leaves the lock file behind
    proc.wait()
    assert (theirs / ".autosorter" / "autosorter.lock").exists()
    window.set_photo_folder(theirs)
    assert window.photo_folder == theirs


def test_a_long_running_app_does_not_lose_its_lock(tmp_path, other_app):
    other_app(tmp_path)
    old = time.time() - 86400
    try:
        os.utime(tmp_path / "autosorter.lock", (old, old))
    except PermissionError:
        pass  # held open by the other process, which is the point
    assert lock_library(tmp_path) is False


def test_closing_or_switching_releases_the_library(tmp_path, other_app, window):
    for name in "ab":
        (tmp_path / name).mkdir()
    window.set_photo_folder(tmp_path / "a")
    window.set_photo_folder(tmp_path / "b")
    other_app(tmp_path / "a" / ".autosorter")
    window.close()
    other_app(tmp_path / "b" / ".autosorter")


def test_data_folder_on_a_missing_drive_is_reported(tmp_path, window):
    blocker = tmp_path / "file"
    blocker.write_text("")
    window._custom_data_folder, window._data_folder = True, blocker / "data"
    window.set_photo_folder(tmp_path)
    assert "Can't use" in window.toasts[-1]
    assert window.photo_folder is None
