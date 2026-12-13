import gc
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest


@pytest.fixture(scope="session", autouse=True)
def _isolate_qsettings(tmp_path_factory):
    """Redirect QSettings to a throwaway INI file so tests never touch the real registry."""
    from PySide6.QtCore import QSettings

    old_format = QSettings.defaultFormat()
    ini_dir = str(tmp_path_factory.mktemp("qsettings"))
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    for scope in (QSettings.Scope.UserScope, QSettings.Scope.SystemScope):
        QSettings.setPath(QSettings.Format.IniFormat, scope, ini_dir)
    yield
    QSettings.setDefaultFormat(old_format)


@pytest.fixture(autouse=True)
def _cleanup_qt_widgets():
    """Close only the top-level widgets a test created, then collect garbage on the GUI thread.

    Unreleased Qt wrappers sitting in reference cycles can otherwise be finalised by the
    cyclic GC on a *worker* thread started by a later test (thread-pool tests), which
    deadlocks Qt/Shiboken. Flushing deferred deletes and running gc.collect() here, on
    the main (GUI) thread, makes that impossible. GC is never disabled.
    """
    from PySide6.QtWidgets import QApplication
    from shiboken6 import isValid

    app = QApplication.instance()
    before = set(app.topLevelWidgets()) if app is not None else set()
    yield
    app = QApplication.instance()
    if app is not None:
        for w in list(app.topLevelWidgets()):
            if w in before or not isValid(w):
                continue
            try:
                w.close()
                w.deleteLater()
            except RuntimeError:
                pass
        app.sendPostedEvents(None, 0)
        app.processEvents()
    gc.collect()
