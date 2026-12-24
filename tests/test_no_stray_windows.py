"""Building the pages must not make parts of them flash up as small windows of their own."""
from PIL import Image
from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QApplication, QWidget

from autosorter.app.main_window import MainWindow
from autosorter.core.db import Database


class _Watcher(QObject):
    def __init__(self):
        super().__init__()
        self.shown = []

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Show and isinstance(obj, QWidget) and obj.isWindow():
            self.shown.append(type(obj).__name__)
        return False


def test_only_the_main_window_is_shown(tmp_path):
    app = QApplication.instance() or QApplication([])
    thumb = tmp_path / "t.jpg"
    Image.new("RGB", (64, 64)).save(thumb)
    with Database(tmp_path / ".autosorter" / "library.db") as db:
        for k in range(3):
            image_id = db.upsert_image(f"/{k}.jpg", 1, 1.0, status="processed")
            db.update_thumb(image_id, str(thumb), 64, 64)
            face = db.insert_face(image_id, 0, 0, 9, 9, 0.9, thumb_path=str(thumb))
            if k:
                db.assign_face_to_person(face, db.insert_person(f"P{k}", None))

    watcher = _Watcher()
    app.installEventFilter(watcher)
    try:
        win = MainWindow()
        win.show()
        for folder in (None, tmp_path):  # the empty pages, then the filled ones
            if folder:
                win.set_photo_folder(folder)
            for key in ("photos", "people", "albums", "similar", "favorites", "export", "settings", "home"):
                win.navigate_to(key)
                app.processEvents()
    finally:
        app.removeEventFilter(watcher)
    assert set(watcher.shown) == {"MainWindow"}
