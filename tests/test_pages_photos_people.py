"""Tests for Photos, Favorites, and People pages."""
import os
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from autosorter.app.main_window import MainWindow
from autosorter.app.people_panel import MergePersonDialog, _merge_with_undo
from autosorter.core.db import Database


def _seed_library(tmp_path):
    photos = tmp_path / "Family"
    data_dir = photos / ".autosorter"
    thumbs = data_dir / "thumbs"
    thumbs.mkdir(parents=True)
    t_path = thumbs / "t0.jpg"
    Image.new("RGB", (140, 140), (70, 100, 140)).save(t_path)

    with Database(data_dir / "library.db") as db:
        img_ids = []
        for i in range(6):
            img_id = db.upsert_image(
                str(photos / f"img_{i}.jpg"), 1000 + i, 1.0 + i,
                sha256=f"sha_{i}", thumb_path=str(t_path), status="processed",
            )
            img_ids.append(img_id)
        fid1 = db.insert_face(img_ids[0], 10, 10, 40, 40, 0.96, landmarks="[]", quality=0.9, thumb_path=str(t_path))
        pid1 = db.insert_person("Person 1", b"\x00" * 512, face_count=1, cover_face_id=fid1)
        db.assign_face_to_person(fid1, pid1)

        fid2 = db.insert_face(img_ids[1], 10, 10, 40, 40, 0.96, landmarks="[]", quality=0.9, thumb_path=str(t_path))
        pid2 = db.insert_person("Alice", b"\x00" * 512, face_count=1, cover_face_id=fid2)
        db.assign_face_to_person(fid2, pid2)
        db.rename_person(pid2, "Alice")
    return photos, pid1, pid2


def test_photos_favorites_hover_heart_and_multiselect(tmp_path):
    app = QApplication.instance() or QApplication([])
    photos_dir, _p1, _p2 = _seed_library(tmp_path)

    win = MainWindow()
    win.resize(1100, 720)
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    app.processEvents()

    # Visit Favorites while empty
    win.navigate_to("favorites")
    app.processEvents()
    fav_page = win._pages["favorites"]
    assert fav_page._empty.isVisible() is True

    # Visit Photos
    win.navigate_to("photos")
    app.processEvents()
    photos_page = win._pages["photos"]
    assert photos_page._grid.model().rowCount() == 6

    # Click heart overlay on item 0 -> adds to Favorites
    heart_pos = photos_page._grid.hit_heart_pos_for_row(0)
    assert heart_pos is not None
    QTest.mouseClick(photos_page._grid.viewport(), Qt.MouseButton.LeftButton, pos=heart_pos)
    app.processEvents()
    assert win.collections_store.favorite_count() == 1
    assert win._nav_rows["favorites"]._count_lbl.text() == "1"

    # Toggle Select mode -> select 2 items -> floating bar visible
    photos_page._select_btn.setChecked(True)
    app.processEvents()
    sm = photos_page._grid.selectionModel()
    m = photos_page._grid.model()
    sm.select(m.index(1), sm.SelectionFlag.Select)
    sm.select(m.index(2), sm.SelectionFlag.Select)
    app.processEvents()
    assert photos_page._action_bar.isVisible() is True
    assert photos_page._sel_count_lbl.text() == "2 selected"

    photos_page._on_bulk_favorite()
    assert win.collections_store.favorite_count() == 3

    win.navigate_to("favorites")
    app.processEvents()
    assert fav_page._empty.isVisible() is False
    assert fav_page._grid.model().rowCount() == 3

    win.close()
    app.processEvents()


def test_people_grid_inline_rename_hide_undo_and_detail(tmp_path):
    app = QApplication.instance() or QApplication([])
    photos_dir, pid1, pid2 = _seed_library(tmp_path)

    win = MainWindow()
    win.resize(1100, 720)
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    app.processEvents()

    win.navigate_to("people")
    app.processEvents()
    people_page = win._pages["people"]
    assert len(people_page._cards) == 2

    # Unnamed person shows "Name this person"
    unnamed = [c for c in people_page._cards if c._person_id == pid1][0]
    assert unnamed._name_label.fullText() == "Name this person"

    # Inline rename
    unnamed._start_rename()
    unnamed._name_edit.setText("Grandpa")
    unnamed._finish_rename()
    assert unnamed._name_label.fullText() == "Grandpa"

    # Hide with Undo
    people_page._on_hide_requested(pid2, "Alice")
    app.processEvents()
    assert len(people_page._cards) == 1
    assert people_page._hidden_toggle_btn.isVisible() is True
    assert win._toast.isVisible() is True

    # Trigger Undo in toast -> restores Alice
    win._toast._on_undo()
    app.processEvents()
    assert len(people_page._cards) == 2

    # Open inline detail view
    people_page.open_person(pid1)
    app.processEvents()
    assert people_page._stack.currentWidget() is people_page._detail_view
    assert people_page._detail_view._face_view.model().rowCount() == 1
    people_page._show_grid_view()
    app.processEvents()

    # MergePersonDialog: fixed 420 px opaque card, disabled Merge until row selected, all rows inside scroll area
    dlg = MergePersonDialog(pid1, "Grandpa", photos_dir / ".autosorter", people_page)
    assert dlg._card.width() == 420
    assert dlg._merge_btn.isEnabled() is False
    assert len(dlg._rows) == 1
    dlg._rows[0].selected.emit(pid2, "Alice")
    assert dlg._merge_btn.isEnabled() is True
    assert dlg.get_selected_target_id() == pid2
    dlg.close()

    # Merge + Undo restores both people
    src_name, dst_name, undo_fn = _merge_with_undo(photos_dir / ".autosorter", pid1, pid2)
    people_page.load_persons()
    assert len(people_page._cards) == 1
    people_page._show_merge_toast(f'Merged "{src_name}" into "{dst_name}".', undo_fn)
    assert win._toast.isVisible() is True
    win._toast._undo_btn.click()
    app.processEvents()
    assert len(people_page._cards) == 2

    win.close()
    app.processEvents()


def test_person_detail_multi_select_shift_and_unassign(tmp_path):
    from PIL import Image as PILImage
    from PySide6.QtWidgets import QDialog

    app = QApplication.instance() or QApplication([])
    photos_dir, pid1, pid2 = _seed_library(tmp_path)
    data_dir = photos_dir / ".autosorter"

    # Give pid1 2 extra faces so it has 3 faces total
    t0 = str(data_dir / "thumbs" / "t0.jpg")
    with Database(data_dir / "library.db") as db:
        for i in range(2, 4):
            p = photos_dir / f"extra_{i}.jpg"
            PILImage.new("RGB", (320, 240), (60, 80, 100)).save(p)
            iid = db.upsert_image(
                str(p),
                p.stat().st_size,
                1500.0 + i,
                sha256=f"extra_sha_{i}",
                width=320,
                height=240,
                thumb_path=t0,
                status="processed",
            )
            fid = db.insert_face(iid, 20, 20, 60, 60, 0.95, landmarks="[]", quality=0.9, thumb_path=t0)
            db.update_embedding(fid, b"\x00" * 512)
            db.assign_face_to_person(fid, pid1)
        db.recompute_person_centroid(pid1)

    win = MainWindow()
    win.resize(1080, 720)
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    win.navigate_to("people")
    app.processEvents()

    people_page = win._pages["people"]
    people_page.open_person(pid1)
    app.processEvents()

    detail = people_page._detail_view
    assert detail._face_view.model().rowCount() == 3
    assert detail._select_btn.isVisible() is True

    # Toggle Select mode and choose 2 faces to shift to Alice (pid2)
    detail._select_btn.setChecked(True)
    app.processEvents()
    model = detail._face_view.model()
    sel_model = detail._face_view.selectionModel()
    sel_model.select(model.index(0), sel_model.SelectionFlag.Select)
    sel_model.select(model.index(1), sel_model.SelectionFlag.Select)
    app.processEvents()

    assert len(detail._face_view.selected_faces()) == 2
    assert detail._action_bar.isVisible() is True

    with patch("autosorter.app.people_panel.MoveFaceDialog") as mock_dlg:
        inst = mock_dlg.return_value
        inst.exec.return_value = QDialog.DialogCode.Accepted
        inst.get_result.return_value = (pid2, None)
        detail._on_bulk_shift()
    app.processEvents()

    assert detail._face_view.model().rowCount() == 1
    assert detail._action_bar.isVisible() is False
    with Database(data_dir / "library.db") as db:
        assert len(db.get_faces_for_person(pid2)) == 3

    # Bulk unassign remaining face from pid1 -> moves to Unassigned Faces
    detail._select_btn.setChecked(True)
    sel_model = detail._face_view.selectionModel()
    sel_model.select(detail._face_view.model().index(0), sel_model.SelectionFlag.Select)
    app.processEvents()
    detail._on_bulk_unassign()
    app.processEvents()

    with Database(data_dir / "library.db") as db:
        assert len(db.get_unknown_faces()) == 1

    # Permanently remove 1 face from Alice (pid2) via PersonDetailPanel
    from PySide6.QtWidgets import QMessageBox

    people_page.open_person(pid2)
    app.processEvents()
    assert detail._face_view.model().rowCount() == 3
    detail._select_btn.setChecked(True)
    detail._face_view.selectionModel().select(
        detail._face_view.model().index(0),
        detail._face_view.selectionModel().SelectionFlag.Select,
    )
    app.processEvents()
    with patch("PySide6.QtWidgets.QMessageBox.question", return_value=QMessageBox.StandardButton.Yes):
        detail._on_bulk_delete()
    app.processEvents()
    assert detail._face_view.model().rowCount() == 2
    with Database(data_dir / "library.db") as db:
        assert len(db.get_faces_for_person(pid2)) == 2
        assert len(db.get_unknown_faces()) == 1

    win.close()
    app.processEvents()


def test_delete_person_permanent_and_unassign_modes_survive_rescan(tmp_path):
    """Deleting a person (either removing detections permanently or unassigning) must survive Re-scan."""
    import numpy as np

    from autosorter.core.graph_cluster import run_graph_clustering

    app = QApplication.instance() or QApplication([])
    photos_dir = tmp_path / "Concert"
    data_dir = photos_dir / ".autosorter"
    thumbs = data_dir / "thumbs"
    thumbs.mkdir(parents=True)
    t_path = thumbs / "t0.jpg"
    Image.new("RGB", (140, 140), (70, 100, 140)).save(t_path)

    rng = np.random.default_rng(42)
    pet_base = rng.normal(size=128)
    unwanted_base = rng.normal(size=128)
    friend_base = rng.normal(size=128)

    photo_paths = []
    with Database(data_dir / "library.db") as db:
        for label, base in (("pet", pet_base), ("unwanted", unwanted_base), ("friend", friend_base)):
            for i in range(4):
                p = photos_dir / f"{label}_{i}.jpg"
                Image.new("RGB", (160, 160), (90, 90, 90)).save(p)
                photo_paths.append(p)
                iid = db.upsert_image(
                    str(p), p.stat().st_size, 100.0 + i,
                    sha256=f"{label}_{i}", thumb_path=str(t_path), status="processed",
                )
                v = (base + rng.normal(0, 0.01, 128)).astype(np.float32)
                v /= np.linalg.norm(v)
                fid = db.insert_face(iid, 10, 10, 50, 50, 0.95, landmarks="[]", quality=0.9, thumb_path=str(t_path))
                db.update_embedding(fid, v.tobytes())
        run_graph_clustering(db)
        assert db.count_persons() == 3

        persons = db.get_all_persons()
        pet_pid = persons[0]["id"]
        unwanted_pid = persons[1]["id"]

    win = MainWindow()
    win.resize(1080, 720)
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    win.navigate_to("people")
    app.processEvents()
    people_page = win._pages["people"]
    assert len(people_page._cards) == 3

    # 1. Open pet_pid in detail view and click Delete -> "Remove detections permanently" (AcceptRole default)
    people_page.open_person(pet_pid)
    app.processEvents()
    assert people_page._stack.currentWidget() is people_page._detail_view

    def _click_accept_button(box_self):
        box_self._test_clicked = box_self.defaultButton()
        return 0

    with (
        patch("PySide6.QtWidgets.QMessageBox.exec", _click_accept_button),
        patch("PySide6.QtWidgets.QMessageBox.clickedButton", lambda box_self: box_self._test_clicked),
    ):
        people_page._detail_view._delete_btn.click()
    app.processEvents()

    # Navigated back to grid, person & its detections removed, sentinels written, original files intact
    assert people_page._stack.currentWidget() is not people_page._detail_view
    assert len(people_page._cards) == 2
    assert all(p.is_file() for p in photo_paths)

    # 2. Delete unwanted_pid with "Unassign faces only" (DestructiveRole button)
    def _click_unassign_button(box_self):
        for btn in box_self.buttons():
            if "Unassign" in btn.text():
                box_self._test_clicked = btn
                break
        return 0

    with (
        patch("PySide6.QtWidgets.QMessageBox.exec", _click_unassign_button),
        patch("PySide6.QtWidgets.QMessageBox.clickedButton", lambda box_self: box_self._test_clicked),
    ):
        people_page._on_delete_requested(unwanted_pid, "Name this person")
    app.processEvents()
    assert len(people_page._cards) == 1

    # 3. Re-run clustering (simulating Re-scan): neither deleted person reappears, and no image needs re-detection
    with Database(data_dir / "library.db") as db:
        assert db.get_pipeline_state()["needs_detection"] == 0
        run_graph_clustering(db)
        assert db.count_persons() == 1

    people_page.load_persons()
    win._update_library_summary()
    app.processEvents()
    assert len(people_page._cards) == 1
    assert win._pages["home"]._primary_btn.text() == "Re-scan"

    win.close()
    app.processEvents()


def test_hidden_unnamed_person_stays_hidden_across_home_sidebar_and_export_after_rescan(tmp_path):
    """Hiding an unnamed person must survive Re-scan across Home, sidebar counts, search, and Export."""
    import numpy as np

    from autosorter.core.graph_cluster import run_graph_clustering

    app = QApplication.instance() or QApplication([])
    photos_dir = tmp_path / "Party"
    data_dir = photos_dir / ".autosorter"
    thumbs = data_dir / "thumbs"
    thumbs.mkdir(parents=True)
    t_path = thumbs / "t0.jpg"
    Image.new("RGB", (140, 140), (70, 100, 140)).save(t_path)

    rng = np.random.default_rng(99)
    b1 = rng.normal(size=128)
    b2 = rng.normal(size=128)

    with Database(data_dir / "library.db") as db:
        for idx, base in enumerate((b1, b2)):
            for i in range(4):
                iid = db.upsert_image(
                    str(photos_dir / f"p_{idx}_{i}.jpg"), 500, 10.0 + i,
                    sha256=f"h_{idx}_{i}", thumb_path=str(t_path), status="processed",
                )
                v = (base + rng.normal(0, 0.01, 128)).astype(np.float32)
                v /= np.linalg.norm(v)
                fid = db.insert_face(iid, 10, 10, 50, 50, 0.95, landmarks="[]", quality=0.9, thumb_path=str(t_path))
                db.update_embedding(fid, v.tobytes())
        run_graph_clustering(db)
        persons = db.get_all_persons()
        assert len(persons) == 2
        hidden_orig_pid = persons[0]["id"]
        named_pid = persons[1]["id"]
        db.rename_person(named_pid, "Alex")

    win = MainWindow()
    win.resize(1100, 720)
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos_dir)):
        win._pick_photo_folder()
    win.navigate_to("people")
    app.processEvents()

    # Hide the unnamed person (name_is_user_set == 0)
    people_page = win._pages["people"]
    people_page._on_hide_requested(hidden_orig_pid, "Name this person")
    app.processEvents()
    assert len(people_page._cards) == 1

    with Database(data_dir / "library.db") as db:
        run_graph_clustering(db)
        assert db.get_person_by_id(hidden_orig_pid) is not None  # a re-scan keeps the person

        # The id can still change, e.g. when a person's faces are regrouped differently
        db._conn.execute("DELETE FROM persons WHERE id = ?", (hidden_orig_pid,))
        db.clear_orphaned_person_ids()
        run_graph_clustering(db)
        new_ids = {p["id"] for p in db.get_all_persons()}
        assert len(new_ids) == 2
        assert hidden_orig_pid not in new_ids

    # Refresh all surfaces: hidden unnamed person must remain hidden everywhere
    win._update_library_summary()
    people_page.load_persons()
    assert len(people_page._cards) == 1

    win.navigate_to("export")
    app.processEvents()
    export_page = win._pages["export"]
    assert export_page._people_list.count() == 1

    win.navigate_to("home")
    app.processEvents()
    home = win._pages["home"]
    assert len(home._person_chips) == 1
    assert win._nav_rows["people"]._count_lbl.text() == "1"

    win.close()
    app.processEvents()
