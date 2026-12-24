"""Tests for PhotoViewer, AlbumsPanel, and SimilarPanel."""
import os
import sys
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from autosorter.core.collections_store import CollectionsStore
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


def test_photo_viewer_zoom_pan_centers_and_moves(tmp_path):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QMouseEvent

    app = QApplication.instance() or QApplication([])
    photos_dir, data_dir, _img_paths, _fids = _seed_library(tmp_path)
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
    viewer.resize(640, 480)
    viewer.show()
    app.processEvents()

    # Zoom in past viewport size (4x of 640x480 = 2560x1920)
    for _ in range(6):
        QTest.keyClick(viewer, Qt.Key.Key_Plus)
    app.processEvents()

    hbar = viewer._scroll.horizontalScrollBar()
    vbar = viewer._scroll.verticalScrollBar()
    assert hbar.maximum() > 100
    assert vbar.maximum() > 100
    # Zoom starts centered (never stuck at right/bottom corner or 0)
    assert 0 < hbar.value() < hbar.maximum()
    assert 0 < vbar.value() < vbar.maximum()
    assert viewer._canvas._can_pan is True

    # Mouse click-and-drag pans left/right and up/down
    mid_x = hbar.value()
    mid_y = vbar.value()
    canvas = viewer._canvas
    c_center = canvas.rect().center()
    g_start = canvas.mapToGlobal(c_center)
    g_move = g_start + QPoint(-60, -40)

    p_ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        QPointF(c_center),
        QPointF(g_start),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    m_ev = QMouseEvent(
        QMouseEvent.Type.MouseMove,
        QPointF(c_center + QPoint(-60, -40)),
        QPointF(g_move),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    r_ev = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(c_center + QPoint(-60, -40)),
        QPointF(g_move),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    canvas.mousePressEvent(p_ev)
    canvas.mouseMoveEvent(m_ev)
    canvas.mouseReleaseEvent(r_ev)
    app.processEvents()

    assert hbar.value() > mid_x
    assert vbar.value() > mid_y

    # Shift+Left moves back left without switching photo
    before_left = hbar.value()
    QTest.keyClick(viewer, Qt.Key.Key_Left, Qt.KeyboardModifier.ShiftModifier)
    app.processEvents()
    assert hbar.value() < before_left
    assert viewer._current_index == 0

    # Fit (0) resets scrollbars
    QTest.keyClick(viewer, Qt.Key.Key_0)
    app.processEvents()
    assert viewer._zoom_mode == "fit"
    assert hbar.value() == 0
    assert vbar.value() == 0

    viewer.close()
    app.processEvents()


def test_albums_unassigned_recheck_and_multi_select_shift(tmp_path):
    from PIL import Image as PILImage

    app = QApplication.instance() or QApplication([])
    photos_dir, data_dir, _img_paths, _fids = _seed_library(tmp_path)

    # Add 2 more photos with unassigned faces:
    # - u_match matches Alice (_unit_vec(0, noise=0.05))
    # - u_other_1 and u_other_2 are distinct faces to multi-select & shift to Bob
    with Database(data_dir / "library.db") as db:
        persons = {p["display_name"]: p["id"] for p in db.get_all_persons()}
        alice_id = persons["Alice"]
        bob_id = persons["Bob"]
        t0 = str(data_dir / "thumbs" / "t0.jpg")
        for idx, (fname, emb) in enumerate(
            [
                ("photo_u1.jpg", _unit_vec(0, noise=0.05)),
                ("photo_u2.jpg", _unit_vec(12)),
                ("photo_u3.jpg", _unit_vec(15)),
            ],
            start=10,
        ):
            p = photos_dir / fname
            PILImage.new("RGB", (640, 480), (90, 90, 90)).save(p)
            iid = db.upsert_image(
                str(p),
                p.stat().st_size,
                2000.0 + idx,
                sha256=f"sha_{idx}",
                width=640,
                height=480,
                thumb_path=t0,
                status="processed",
            )
            fid = db.insert_face(iid, 50, 50, 90, 90, 0.95, landmarks="[]", quality=0.9, thumb_path=t0)
            db.update_embedding(fid, emb)

    win = MainWindow()
    win.resize(1100, 760)
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    win.navigate_to("albums")
    app.processEvents()

    albums_page = win._pages["albums"]
    albums_page._open_album("smart", "unknown")
    app.processEvents()

    assert albums_page._detail_recheck_btn.isVisible() is True
    assert albums_page._detail_select_btn.isVisible() is True
    assert albums_page._detail_face_view.model().rowCount() == 4

    # First click on an unassigned face selects it without opening the viewer;
    # clicking the already-selected face again opens it full size.
    fv = albums_page._detail_face_view
    idx0 = fv.model().index(0)
    pos0 = fv.visualRect(idx0).center()
    with patch.object(win, "_open_photo_viewer") as mock_open:
        QTest.mouseClick(fv.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos0)
        app.processEvents()
        assert len(fv.selected_faces()) == 1
        assert mock_open.call_count == 0
        QTest.mouseClick(fv.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos0)
        app.processEvents()
        assert mock_open.call_count == 1
    fv.clearSelection()
    app.processEvents()

    # Recheck matches u_match -> Alice
    with patch("PySide6.QtWidgets.QMessageBox.information"):
        albums_page._on_recheck_unknown_clicked()
        assert albums_page._detail_recheck_btn.isEnabled() is False
        assert win._has_running_workers()  # closing the window waits for it
        while albums_page._recheck_worker is not None:
            app.processEvents()
    assert albums_page._detail_recheck_btn.isEnabled() is True
    assert albums_page._detail_face_view.model().rowCount() == 3

    with Database(data_dir / "library.db") as db:
        assert len(db.get_faces_for_person(alice_id)) == 3

    # Multi-select remaining unassigned faces and shift 2 of them at once to Bob
    albums_page._detail_select_btn.setChecked(True)
    app.processEvents()
    model = albums_page._detail_face_view.model()
    sel_model = albums_page._detail_face_view.selectionModel()
    sel_model.select(model.index(0), sel_model.SelectionFlag.Select)
    sel_model.select(model.index(1), sel_model.SelectionFlag.Select)
    app.processEvents()

    assert len(albums_page._detail_face_view.selected_faces()) == 2
    assert albums_page._face_action_bar.isVisible() is True

    with patch("autosorter.app.albums_panel.MoveFaceDialog") as mock_dlg:
        from PySide6.QtWidgets import QDialog

        inst = mock_dlg.return_value
        inst.exec.return_value = QDialog.DialogCode.Accepted
        inst.get_result.return_value = (bob_id, None)
        albums_page._on_bulk_shift_unknown()
    app.processEvents()

    assert albums_page._detail_face_view.model().rowCount() == 1
    with Database(data_dir / "library.db") as db:
        assert len(db.get_faces_for_person(bob_id)) == 3
        before_needs = db.count_images_needing_detection()

    # Permanently remove the remaining unassigned face (confirmation Yes)
    from PySide6.QtWidgets import QMessageBox

    rem_face = albums_page._detail_face_view.model().index(0).data(Qt.ItemDataRole.UserRole)
    albums_page._detail_face_view.select_all_faces()
    app.processEvents()
    with patch("PySide6.QtWidgets.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
        albums_page._on_bulk_delete_unknown()
    app.processEvents()

    assert albums_page._detail_face_view.isVisible() is False
    assert albums_page._detail_empty.isVisible() is True
    with Database(data_dir / "library.db") as db:
        assert len(db.get_unknown_faces()) == 0
        # Sentinel keeps image marked as detected so re-scans never bring the face back
        assert db.count_images_needing_detection() == before_needs
        img_row = db.get_image_by_id(rem_face["image_id"])
        assert img_row is not None and os.path.isfile(img_row["path"])

    win.close()
    app.processEvents()


def _collect_unhandled(callable_):
    """Run callable_ and return exceptions Qt routed to sys.excepthook (it swallows them)."""
    errors = []
    old_hook = sys.excepthook
    sys.excepthook = lambda et, ev, tb: errors.append(ev)
    try:
        callable_()
    finally:
        sys.excepthook = old_hook
    return errors


def test_connect_theme_changed_ignores_destroyed_widgets():
    from PySide6.QtCore import QEvent

    from autosorter.app.theme import connect_theme_changed, get_theme_manager

    app = QApplication.instance() or QApplication([])

    class Probe(QLabel):
        calls = 0

        def _on_theme_changed(self, _tokens) -> None:
            self.calls += 1

    tm = get_theme_manager()
    probe = Probe()
    connect_theme_changed(probe, "_on_theme_changed")
    tm.theme_changed.emit(tm.tokens)
    assert probe.calls == 1

    probe.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()

    # The C++ widget is gone; a later theme change must neither raise nor call it.
    errors = _collect_unhandled(lambda: tm.theme_changed.emit(tm.tokens))
    assert errors == []
    assert probe.calls == 1


def test_theme_switch_after_browsing_and_closed_viewers_are_released(tmp_path):
    from autosorter.app.theme import ThemeManager, get_theme_manager

    app = QApplication.instance() or QApplication([])
    photos_dir, data_dir, _img_paths, _fids = _seed_library(tmp_path)
    tm = get_theme_manager()
    orig_pref = tm.preference

    win = MainWindow()
    win.resize(1100, 760)
    win.show()
    try:
        with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
            win._pick_photo_folder()
        # Visit pages that build and discard many themed cards/tiles.
        for key in ("people", "albums", "similar", "people", "albums", "home"):
            win.navigate_to(key)
            app.processEvents()

        with Database(data_dir / "library.db") as db:
            images = list(db.get_all_images_with_thumbs())
        win._open_photo_viewer(images[0], images)
        assert len(win._viewers) == 1
        viewer = win._viewers[0]
        viewer.close()
        app.processEvents()
        assert win._viewers == [], "closed viewers must not be retained"

        def toggle() -> None:
            for pref in (ThemeManager.PREF_DARK, ThemeManager.PREF_LIGHT, ThemeManager.PREF_DARK):
                tm.set_preference(pref)
                app.processEvents()

        assert _collect_unhandled(toggle) == []
    finally:
        tm.set_preference(orig_pref)
        win.close()
        app.processEvents()
