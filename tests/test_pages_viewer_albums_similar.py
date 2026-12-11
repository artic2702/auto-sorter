"""Tests for PhotoViewer, AlbumsPanel, and SimilarPanel."""
import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from autosorter.app.collections_store import CollectionsStore
from autosorter.app.main_window import MainWindow
from autosorter.app.photo_viewer import PhotoViewer
from autosorter.core.db import Database


def _unit_vec(index: int, noise: float = 0.0) -> bytes:
    vec = np.zeros(128, dtype=np.float32)
    vec[index % 128] = 1.0
    if noise:
        vec[(index + 1) % 128] = noise
    vec /= np.linalg.norm(vec)
    return vec.tobytes()


def _seed_library(tmp_path):
    photos = tmp_path / "Trip"
    data_dir = photos / ".autosorter"
    thumbs = data_dir / "thumbs"
    thumbs.mkdir(parents=True)

    t0 = thumbs / "t0.jpg"
    t1 = thumbs / "t1.jpg"
    Image.new("RGB", (140, 140), (70, 100, 140)).save(t0)
    Image.new("RGB", (140, 140), (140, 90, 70)).save(t1)

    img_paths = []
    for i in range(4):
        p = photos / f"photo_{i}.jpg"
        Image.new("RGB", (640, 480), (50 + i * 30, 80, 130)).save(p)
        img_paths.append(p)

    with Database(data_dir / "library.db") as db:
        img_ids = []
        for i, p in enumerate(img_paths):
            img_id = db.upsert_image(
                str(p),
                p.stat().st_size,
                1000.0 + i,
                sha256=f"sha_{i}",
                width=640,
                height=480,
                taken_at=f"2025-07-0{i + 1} 12:00",
                thumb_path=str(t0 if i % 2 == 0 else t1),
                status="processed",
            )
            img_ids.append(img_id)

        # Mark photo_3 as doc/screenshot
        db._conn.execute("UPDATE images SET doc_score = 0.92 WHERE id = ?", (img_ids[3],))
        db._commit()

        # Two people on photo_0 -> Group photo + Similar matches
        fid1 = db.insert_face(img_ids[0], 40, 40, 100, 100, 0.98, landmarks="[]", quality=0.95, thumb_path=str(t0))
        db.update_embedding(fid1, _unit_vec(0))
        pid1 = db.insert_person("Alice", _unit_vec(0), face_count=1, cover_face_id=fid1)
        db.assign_face_to_person(fid1, pid1)
        db.rename_person(pid1, "Alice")

        fid2 = db.insert_face(img_ids[0], 240, 50, 100, 100, 0.95, landmarks="[]", quality=0.90, thumb_path=str(t1))
        db.update_embedding(fid2, _unit_vec(1))
        pid2 = db.insert_person("Bob", _unit_vec(1), face_count=1, cover_face_id=fid2)
        db.assign_face_to_person(fid2, pid2)
        db.rename_person(pid2, "Bob")

        # Similar face to Alice on photo_1
        fid3 = db.insert_face(img_ids[1], 100, 60, 90, 90, 0.94, landmarks="[]", quality=0.88, thumb_path=str(t0))
        db.update_embedding(fid3, _unit_vec(0, noise=0.1))
        db.assign_face_to_person(fid3, pid1)

        # Unassigned face on photo_2
        fid4 = db.insert_face(img_ids[2], 120, 80, 95, 95, 0.92, landmarks="[]", quality=0.85, thumb_path=str(t1))
        db.update_embedding(fid4, _unit_vec(5))

    return photos, data_dir, img_paths, [fid1, fid2, fid3, fid4]


def test_photo_viewer_navigation_zoom_tags_info_and_favorite(tmp_path):
    app = QApplication.instance() or QApplication([])
    photos_dir, data_dir, img_paths, _fids = _seed_library(tmp_path)
    store = CollectionsStore(data_dir)
    with Database(data_dir / "library.db") as db:
        images = list(db.get_all_images_with_thumbs())
        faces = [f for f in db.get_faces_for_image(images[0]["id"]) if f["det_score"] >= 0]

    viewer = PhotoViewer(
        images[0]["path"],
        faces,
        data_folder=data_dir,
        image_list=images,
        collections_store=store,
    )
    viewer.show()
    app.processEvents()

    assert viewer._current_index == 0
    assert viewer._pos_lbl.text() == "1 of 4"
    assert viewer._prev_btn.isEnabled() is False
    assert viewer._next_btn.isEnabled() is True
    assert viewer._zoom_mode == "fit"
    assert viewer._fit_btn.isChecked() is True
    assert viewer._zoom_lbl.text().endswith("%")

    # Arrow navigation updates "N of M"
    QTest.keyClick(viewer, Qt.Key.Key_Right)
    app.processEvents()
    assert viewer._current_index == 1
    assert viewer._pos_lbl.text() == "2 of 4"
    assert viewer._title_lbl.text() == img_paths[1].name
    assert viewer._prev_btn.isEnabled() is True

    QTest.keyClick(viewer, Qt.Key.Key_Left)
    app.processEvents()
    assert viewer._current_index == 0
    assert viewer._pos_lbl.text() == "1 of 4"

    # Zoom in then reset Fit
    base_zoom = viewer._zoom_factor
    viewer._adjust_zoom(1.25)
    app.processEvents()
    assert viewer._zoom_mode == "custom"
    assert viewer._fit_btn.isChecked() is False
    assert viewer._zoom_factor > base_zoom
    assert viewer._zoom_lbl.text().endswith("%")

    viewer._reset_zoom_fit()
    app.processEvents()
    assert viewer._zoom_mode == "fit"
    assert viewer._fit_btn.isChecked() is True
    assert viewer._zoom_lbl.text().endswith("%")

    # Face tags toggle
    assert viewer._show_face_tags is True
    assert len(viewer._canvas._face_rects) == 2
    viewer._tags_btn.click()
    app.processEvents()
    assert viewer._show_face_tags is False
    assert viewer._canvas._face_rects == []

    # Keyboard zoom (+/-), I for Info, F for Favorite, Esc to close
    zoom_fit = viewer._zoom_factor
    QTest.keyClick(viewer, Qt.Key.Key_Plus)
    app.processEvents()
    assert viewer._zoom_mode == "custom"
    assert viewer._zoom_factor > zoom_fit

    QTest.keyClick(viewer, Qt.Key.Key_Minus)
    app.processEvents()
    assert viewer._zoom_factor < zoom_fit * 1.25

    QTest.keyClick(viewer, Qt.Key.Key_0)
    app.processEvents()
    assert viewer._zoom_mode == "fit"

    # Info drawer toggle via I key + clickable person button
    assert viewer._info_drawer.isVisible() is False
    QTest.keyClick(viewer, Qt.Key.Key_I)
    app.processEvents()
    assert viewer._info_drawer.isVisible() is True
    assert "640" in viewer._info_details_lbl.text()
    assert viewer._info_people_lay.count() == 2

    # Favorite toggle persists to CollectionsStore (via F key)
    QTest.keyClick(viewer, Qt.Key.Key_F)
    app.processEvents()
    assert store.is_favorite(images[0]) is True

    # Esc closes viewer
    QTest.keyClick(viewer, Qt.Key.Key_Escape)
    app.processEvents()
    assert viewer.isVisible() is False


def test_albums_smart_custom_crud_undo_and_inline_detail(tmp_path):
    app = QApplication.instance() or QApplication([])
    photos_dir, _data_dir, _img_paths, _fids = _seed_library(tmp_path)

    win = MainWindow()
    win.resize(1100, 760)
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    app.processEvents()

    win.navigate_to("albums")
    app.processEvents()
    albums_page = win._pages["albums"]

    # Smart albums: Group Photos, Unassigned Faces, Text & Documents
    smart_keys = {t._key for t in albums_page._smart_tiles}
    assert smart_keys == {"group", "unknown", "docs"}
    assert albums_page._stack.currentIndex() == 0

    # Open Group Photos inline detail -> virtualized PhotoGridView with 1 photo
    albums_page._open_album("smart", "group")
    app.processEvents()
    assert albums_page._stack.currentIndex() == 1
    assert albums_page._detail_title.text() == "Group Photos"
    assert albums_page._detail_photo_grid.model().rowCount() == 1
    albums_page._show_overview()
    app.processEvents()
    assert albums_page._stack.currentIndex() == 0

    # Open Unassigned Faces inline detail -> virtualized QListView
    albums_page._open_album("smart", "unknown")
    app.processEvents()
    assert albums_page._detail_face_view.isVisible() is True
    assert albums_page._detail_face_view.model().rowCount() == 1
    albums_page._show_overview()
    app.processEvents()

    # Create custom album via dialog, add photo, rename, delete + undo
    with patch("PySide6.QtWidgets.QInputDialog.getText", return_value=("Summer Trip", True)):
        albums_page._on_create_album()
    app.processEvents()
    assert len(albums_page._custom_tiles) == 1
    aid = albums_page._custom_tiles[0]._key

    win.collections_store.add_to_album(
        aid, [{"path": str(photos_dir / "photo_0.jpg"), "sha256": "sha_0"}]
    )
    albums_page._open_album("custom", aid)
    app.processEvents()
    assert albums_page._detail_photo_grid.model().rowCount() == 1

    # Detail photo right-click menu: Open, Favorite, Add to album, Remove from album (never Cut/Copy/Paste)
    row0 = albums_page._detail_photo_grid.model().index(0).data(Qt.ItemDataRole.UserRole)
    menu, *_rest = albums_page._build_detail_photo_menu(row0)
    captured_actions = [a.text() for a in menu.actions() if a.text()]
    assert "Open" in captured_actions
    assert any("favorites" in t.lower() for t in captured_actions)
    assert "Add to album" in captured_actions
    assert "Remove from album" in captured_actions
    assert not any(bad in captured_actions for bad in ("Cut", "Copy", "Paste"))
    menu.deleteLater()

    albums_page._show_overview()

    with patch("PySide6.QtWidgets.QInputDialog.getText", return_value=("Summer 2025", True)):
        albums_page._on_rename_album(aid, "Summer Trip")
    app.processEvents()
    assert albums_page._custom_tiles[0]._title == "Summer 2025"

    albums_page._on_delete_album(aid, "Summer 2025")
    app.processEvents()
    assert len(albums_page._custom_tiles) == 0
    assert win._toast.isVisible() is True
    win._toast._undo_btn.click()
    app.processEvents()
    assert len(albums_page._custom_tiles) == 1

    win.close()
    app.processEvents()


def test_similar_empty_ranked_results_and_query_switch(tmp_path):
    app = QApplication.instance() or QApplication([])

    # Empty state: library with < 2 embedded faces
    empty_photos = tmp_path / "EmptyLib"
    empty_data = empty_photos / ".autosorter"
    empty_data.mkdir(parents=True)
    with Database(empty_data / "library.db") as db:
        db.upsert_image(str(empty_photos / "only.jpg"), 500, 1.0, sha256="x", status="processed")

    win = MainWindow()
    win.resize(1100, 760)
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(empty_photos)):
        win._pick_photo_folder()
    win.navigate_to("similar")
    app.processEvents()
    sim_page = win._pages["similar"]
    assert sim_page._empty.isVisible() is True
    assert sim_page._content.isVisible() is False

    # Switch to seeded library -> ranked matches + face switching
    photos_dir, _data_dir, _img_paths, [fid1, fid2, fid3, _fid4] = _seed_library(tmp_path)
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    win.navigate_to("similar")
    app.processEvents()

    assert sim_page._empty.isVisible() is False
    assert sim_page._content.isVisible() is True
    assert len(sim_page._picker_chips) >= 2

    # Selecting Alice's face (fid1) returns fid3 (~99.5%) and hides orthogonal 0% faces
    sim_page._select_query_face(fid1)
    app.processEvents()
    assert sim_page._query_name.text() == "Alice"
    sims = [
        int(next(lbl.text() for lbl in t.findChildren(QLabel) if "% match" in lbl.text()).split("%")[0])
        for t in sim_page._result_tiles
    ]
    assert len(sims) == 1
    assert 95 < sims[0] <= 99

    # Picker shows 1 entry per person (exact label match, named first)
    chip_labels = [ch.findChildren(QLabel)[1].fullText() for ch in sim_page._picker_chips]
    assert len(chip_labels) == len(set(chip_labels))
    assert "Alice" in chip_labels
    assert sim_page._query_name.text() in chip_labels

    # Switch query to Bob (fid2) -> no close matches -> friendly empty match message
    sim_page._select_query_face(fid2)
    app.processEvents()
    assert sim_page._query_name.text() == "Bob"
    assert len(sim_page._result_tiles) == 0
    assert sim_page._no_matches_lbl.isVisible() is True

    win.close()
    app.processEvents()
