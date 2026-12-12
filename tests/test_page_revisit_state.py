"""Revisiting a page from the sidebar must restore its open detail view with content."""
import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtWidgets import QApplication

from autosorter.app.main_window import MainWindow
from autosorter.core.db import Database


def _seed(tmp_path):
    photos = tmp_path / "Family"
    data_dir = photos / ".autosorter"
    thumbs = data_dir / "thumbs"
    thumbs.mkdir(parents=True)
    t_path = thumbs / "t0.jpg"
    Image.new("RGB", (140, 140), (70, 100, 140)).save(t_path)

    with Database(data_dir / "library.db") as db:
        img_ids = [
            db.upsert_image(
                str(photos / f"img_{i}.jpg"), 1000 + i, 1.0 + i,
                sha256=f"sha_{i}", thumb_path=str(t_path), status="processed",
            )
            for i in range(4)
        ]
        f1 = db.insert_face(img_ids[0], 10, 10, 40, 40, 0.96, landmarks="[]", quality=0.9, thumb_path=str(t_path))
        f2 = db.insert_face(img_ids[1], 10, 10, 40, 40, 0.96, landmarks="[]", quality=0.9, thumb_path=str(t_path))
        pid = db.insert_person("Aditya", b"\x00" * 512, face_count=2, cover_face_id=f1)
        db.assign_face_to_person(f1, pid)
        db.assign_face_to_person(f2, pid)
        db.rename_person(pid, "Aditya")

        # One unassigned face so the "Unassigned Faces" smart album exists
        f3 = db.insert_face(img_ids[2], 10, 10, 40, 40, 0.95, landmarks="[]", quality=0.9, thumb_path=str(t_path))
        db.update_embedding(f3, b"\x00" * 512)
    return photos, pid


def test_revisiting_people_and_albums_restores_open_detail(tmp_path):
    app = QApplication.instance() or QApplication([])
    photos_dir, pid = _seed(tmp_path)

    win = MainWindow()
    win.resize(1100, 720)
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    app.processEvents()

    # People -> open Aditya -> Favorites -> back to People
    win.navigate_to("people")
    app.processEvents()
    people = win._pages["people"]
    people.open_person(pid)
    app.processEvents()
    assert people._detail_view._face_view.model().rowCount() == 2

    win.navigate_to("favorites")
    app.processEvents()
    win.navigate_to("people")
    app.processEvents()

    assert people._stack.currentWidget() is people._detail_view
    assert people._detail_view._name_lbl.text() == "Aditya"
    assert people._detail_view._face_view.model() is not None
    assert people._detail_view._face_view.model().rowCount() == 2

    # Back button still returns to a populated People grid
    people._show_grid_view()
    win.navigate_to("photos")
    app.processEvents()
    win.navigate_to("people")
    app.processEvents()
    assert people._stack.currentIndex() == 0
    assert len(people._cards) == 1

    # Albums -> open Unassigned Faces -> Photos -> back to Albums
    win.navigate_to("albums")
    app.processEvents()
    albums = win._pages["albums"]
    albums._open_album("smart", "unknown")
    app.processEvents()
    assert albums._detail_face_view.model().rowCount() == 1

    win.navigate_to("photos")
    app.processEvents()
    win.navigate_to("albums")
    app.processEvents()

    assert albums._stack.currentIndex() == 1
    assert albums._detail_title.text() == "Unassigned Faces"
    assert albums._detail_face_view.isVisible() is True
    assert albums._detail_face_view.model().rowCount() == 1

    win.close()
    app.processEvents()
