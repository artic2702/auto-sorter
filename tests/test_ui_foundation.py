"""Tests for UI foundation: theme, icon cache, collections store, widgets, shell, and Home."""
import os
import sys
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtWidgets import QApplication, QWidget

from autosorter.core.collections_store import CollectionsStore
from autosorter.app.icons import clear_icon_cache, get_icon_pixmap
from autosorter.app.main_window import MainWindow, SIDEBAR_COLLAPSED_WIDTH, SIDEBAR_EXPANDED_WIDTH
from autosorter.app.theme import DARK_TOKENS, LIGHT_TOKENS, ThemeManager, generate_qss
from autosorter.app.widgets import AvatarLabel, ElidedLabel, EmptyStateWidget, ToastBanner
from autosorter.core.db import Database


def test_theme_tokens_and_qss_generation():
    qss_dark = generate_qss(DARK_TOKENS)
    qss_light = generate_qss(LIGHT_TOKENS)
    assert DARK_TOKENS.accent in qss_dark
    assert LIGHT_TOKENS.accent in qss_light
    assert 'QPushButton[variant="primary"]' in qss_dark


def test_theme_manager_switch_and_qsettings():
    QApplication.instance() or QApplication([])
    tm = ThemeManager()
    orig = tm.preference
    try:
        tm.set_preference("light")
        assert tm.tokens.name == "light"
        tm.set_preference("dark")
        assert tm.tokens.name == "dark"
    finally:
        tm.set_preference(orig)


def test_icon_cache_reuses_pixmaps():
    QApplication.instance() or QApplication([])
    clear_icon_cache()
    pm1 = get_icon_pixmap("home", 16, "#f3f3f4")
    pm2 = get_icon_pixmap("home", 16, "#f3f3f4")
    assert not pm1.isNull()
    assert pm1.cacheKey() == pm2.cacheKey()


def test_collections_store_atomic_favorites_and_moved_photos(tmp_path):
    store = CollectionsStore(tmp_path)
    img1 = {"id": 1, "sha256": "abc123", "path": str(tmp_path / "a.jpg"), "status": "processed"}
    img2 = {"id": 2, "sha256": None, "path": str(tmp_path / "b.jpg"), "status": "processed"}

    assert store.toggle_favorite(img1) is True
    assert store.is_favorite(img1) is True
    assert store.favorite_count() == 1

    reloaded = CollectionsStore(tmp_path)
    moved_img1 = {"id": 1, "sha256": "abc123", "path": str(tmp_path / "sub" / "a.jpg"), "status": "processed"}
    missing_img2 = {"id": 2, "sha256": None, "path": str(tmp_path / "b.jpg"), "status": "missing"}
    resolved = reloaded.resolve_favorites([moved_img1, missing_img2])
    assert len(resolved) == 1
    assert resolved[0]["path"] == moved_img1["path"]

    aid = reloaded.create_album("Trip", [moved_img1, img2])
    assert len(reloaded.list_albums()) == 1
    reloaded.rename_album(aid, "Summer Trip")
    assert reloaded.list_albums()[0]["name"] == "Summer Trip"
    assert len(reloaded.resolve_album_photos(aid, [moved_img1])) == 1
    backup = reloaded.delete_album(aid)
    assert backup is not None
    assert len(reloaded.list_albums()) == 0
    reloaded.restore_album(backup)
    assert len(reloaded.list_albums()) == 1


def test_collections_store_hidden_person_survives_recluster(tmp_path):
    store = CollectionsStore(tmp_path)
    store.hide_person(10, "Person 10", face_ids=[101, 102, 103])
    assert store.is_person_hidden(10, {101, 102, 103}) is True
    assert store.is_person_hidden(42, {101, 102, 104}) is True
    assert store.is_person_hidden(99, {201, 202}) is False


def test_foundation_widgets_smoke():
    QApplication.instance() or QApplication([])
    host = QWidget()
    host.resize(800, 600)
    host.show()

    elided = ElidedLabel("C:/very/long/folder/path/for/testing")
    assert elided.fullText().endswith("testing")

    avatar = AvatarLabel(64)
    avatar.set_person(None, "Alice Smith")
    assert avatar.pixmap() is not None and not avatar.pixmap().isNull()

    empty = EmptyStateWidget("No photos yet", "Choose folder")
    assert empty is not None

    toast = ToastBanner(host)
    toast.show_message("Saved", duration_ms=50)
    assert toast.isVisible()
    toast.dismiss()
    assert not toast.isVisible()
    host.close()


def test_shell_lazy_pages_and_dashboard_states(tmp_path):
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.resize(1120, 740)
    win.show()
    app.processEvents()

    # Only 'home' should be instantiated lazily at startup
    assert list(win._pages.keys()) == ["home"]
    home = win._pages["home"]
    assert home._first_run_empty.isVisible() is True
    assert home._scroll.isVisible() is False
    assert win._sidebar.width() == SIDEBAR_EXPANDED_WIDTH
    assert win._collapse_btn.isVisible() is False
    # On first run (no folder), only home & settings are enabled in sidebar
    for k in ("photos", "people", "albums", "similar", "favorites", "export"):
        assert win._nav_rows[k].isEnabled() is False
    assert win._nav_rows["home"].isEnabled() is True
    assert win._nav_rows["settings"].isEnabled() is True

    # Narrow < 900 px auto-collapses sidebar and exposes toggle
    win.resize(840, 600)
    app.processEvents()
    assert win._sidebar.width() == SIDEBAR_COLLAPSED_WIDTH
    assert win._collapse_btn.isVisible() is True

    # Widen back >= 900 px restores 200 px sidebar
    win.resize(1120, 740)
    app.processEvents()
    assert win._sidebar.width() == SIDEBAR_EXPANDED_WIDTH
    assert win._collapse_btn.isVisible() is False

    # Populate library with 30 photos (Recent strip should cap at 24) and 1 pending (Paused)
    photos = tmp_path / "pics"
    data_dir = photos / ".autosorter"
    thumbs = data_dir / "thumbs"
    thumbs.mkdir(parents=True)
    t_path = thumbs / "t0.jpg"
    Image.new("RGB", (120, 90), (80, 120, 200)).save(t_path)

    with Database(data_dir / "library.db") as db:
        for i in range(30):
            img_id = db.upsert_image(
                str(photos / f"p{i}.jpg"), 100, 1.0, sha256=f"s{i}", thumb_path=str(t_path), status="processed"
            )
            if i == 0:
                fid = db.insert_face(img_id, 10, 10, 40, 40, 0.95, landmarks="[]", quality=0.9, thumb_path=str(t_path))
                pid = db.insert_person("Alice", b"\x00" * 512, face_count=1, cover_face_id=fid)
                db.assign_face_to_person(fid, pid)
        db.upsert_image(str(photos / "pending.jpg"), 100, 1.0, sha256="sp", status="pending")

    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos)):
        win._pick_photo_folder()
    app.processEvents()

    for k in ("photos", "people", "albums", "similar", "favorites", "export", "home", "settings"):
        assert win._nav_rows[k].isEnabled() is True

    assert home._first_run_empty.isVisible() is False
    assert home._scroll.isVisible() is True
    assert home._folder_label.fullText() == "pics"
    assert home._folder_label.toolTip() == str(photos)
    assert home._summary_label.text() == "Paused - 30 of 31 photos processed"
    assert home._primary_btn.text() == "Resume"
    assert len(home._person_chips) == 1
    assert home._recent_grid.model().rowCount() == 24
    # Sidebar shows non-zero counts and hides 0 counts
    assert win._nav_rows["photos"]._count_lbl.text() == "31"
    assert win._nav_rows["people"]._count_lbl.text() == "1"
    assert win._nav_rows["albums"]._count_lbl.isVisible() is False
    assert win._nav_rows["favorites"]._count_lbl.isVisible() is False

    # Simulate active scan progress state (divider hidden, summary stays visible)
    home.set_scanning_state(True)
    home.update_scan_progress(2, "Detecting faces", 5, 10, "about 5 s left")
    assert home._scan_area.isVisible() is True
    assert home._status_divider.isVisible() is False
    assert home._summary_label.isVisible() is True
    assert "Detecting faces" in home._scan_detail_label.fullText()
    home.set_scanning_state(False)
    assert home._scan_area.isVisible() is False
    assert home._status_divider.isVisible() is True

    win.close()
    app.processEvents()


def test_home_recent_grid_hover_and_click_activate_photo():
    """Hovering/clicking a Home 'Recently added' tile must not raise and must activate the photo."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from autosorter.app.dashboard_page import _EmbeddedPhotoGrid
    from autosorter.app.photo_grid import PhotoGridModel

    app = QApplication.instance() or QApplication([])
    rows = [
        {"id": 1, "thumb_path": "", "path": "a.jpg"},
        {"id": 2, "thumb_path": "", "path": "b.jpg"},
    ]
    grid = _EmbeddedPhotoGrid()
    grid.setModel(PhotoGridModel(rows, 148))
    grid.resize(600, 300)
    grid.sync_height(600)
    grid.show()
    app.processEvents()

    activated = []
    grid.photo_activated.connect(activated.append)
    center = grid.visualRect(grid.model().index(0)).center()

    errors = []
    old_hook = sys.excepthook
    # Qt swallows Python exceptions raised inside virtual event handlers and routes them
    # to sys.excepthook, so capture them here to turn them into a test failure.
    sys.excepthook = lambda et, ev, tb: errors.append(ev)
    try:
        QTest.mouseMove(grid.viewport(), center)
        QTest.mouseClick(grid.viewport(), Qt.MouseButton.LeftButton, pos=center)
        app.processEvents()
    finally:
        sys.excepthook = old_hook
        grid.close()

    assert errors == [], f"event handler raised: {errors!r}"
    assert len(activated) == 1 and activated[0]["id"] == 1


def test_dashboard_completed_scan_with_unassigned_faces_shows_rescan(tmp_path):
    """Regression: leftover unassigned singleton faces after clustering must not lock Home in 'Resume'."""
    app = QApplication.instance() or QApplication([])
    photos = tmp_path / "concert"
    data_dir = photos / ".autosorter"
    thumbs = data_dir / "thumbs"
    thumbs.mkdir(parents=True)
    t_path = thumbs / "t0.jpg"
    Image.new("RGB", (120, 90), (80, 120, 200)).save(t_path)

    with Database(data_dir / "library.db") as db:
        img1 = db.upsert_image(
            str(photos / "p1.jpg"), 100, 1.0, sha256="s1", thumb_path=str(t_path), status="processed"
        )
        fid1 = db.insert_face(img1, 10, 10, 40, 40, 0.95, landmarks="[]", quality=0.9, thumb_path=str(t_path))
        db.update_embedding(fid1, b"\x01" * 512)
        pid = db.insert_person("Alex", b"\x01" * 512, face_count=1, cover_face_id=fid1)
        db.assign_face_to_person(fid1, pid)

        # Second photo has an embedded singleton face intentionally left unassigned by clustering
        img2 = db.upsert_image(
            str(photos / "p2.jpg"), 100, 2.0, sha256="s2", thumb_path=str(t_path), status="processed"
        )
        fid2 = db.insert_face(img2, 12, 12, 42, 42, 0.91, landmarks="[]", quality=0.8, thumb_path=str(t_path))
        db.update_embedding(fid2, b"\x02" * 512)

        # Third photo has no faces (marked with sentinel)
        img3 = db.upsert_image(
            str(photos / "p3.jpg"), 100, 3.0, sha256="s3", thumb_path=str(t_path), status="processed"
        )
        db.mark_no_faces(img3)

        state = db.get_pipeline_state()
        assert state["unassigned"] == 1
        assert state["pending"] == 0
        assert state["needs_detection"] == 0
        assert state["needs_embedding"] == 0
        assert state["needs_clustering"] == 0

    win = MainWindow()
    win.resize(1100, 720)
    win.show()
    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos)):
        win._pick_photo_folder()
    app.processEvents()

    home = win._pages["home"]
    assert home._primary_btn.text() == "Re-scan"
    assert home._summary_label.text() == "3 photos \u00b7 2 faces \u00b7 1 person"

    # If new embeddings were written and clustering hasn't finished yet, Home shows Resume
    with Database(data_dir / "library.db") as db:
        db.set_meta("needs_clustering", "1")
    win._update_library_summary()
    app.processEvents()
    assert home._primary_btn.text() == "Resume"
    assert home._summary_label.text().startswith("Paused - ")

    # Once clustering completes and clears the flag, Home returns to Re-scan
    with Database(data_dir / "library.db") as db:
        db.set_meta("needs_clustering", "0")
    win._update_library_summary()
    app.processEvents()
    assert home._primary_btn.text() == "Re-scan"

    win.close()
    app.processEvents()
