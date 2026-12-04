"""Tests for UI foundation: theme, icon cache, collections store, and widgets."""
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from autosorter.app.collections_store import CollectionsStore
from autosorter.app.icons import clear_icon_cache, get_icon_pixmap
from autosorter.app.theme import DARK_TOKENS, LIGHT_TOKENS, ThemeManager, generate_qss
from autosorter.app.widgets import EmptyStateWidget, StageStepper, StatCard, ToastBanner


def test_theme_tokens_and_qss_generation():
    qss_dark = generate_qss(DARK_TOKENS)
    qss_light = generate_qss(LIGHT_TOKENS)
    assert DARK_TOKENS.accent in qss_dark
    assert LIGHT_TOKENS.accent in qss_light
    assert "QPushButton[variant=\"primary\"]" in qss_dark


def test_theme_manager_switch_and_qsettings():
    app = QApplication.instance() or QApplication([])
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
    pm1 = get_icon_pixmap("home", 18, "#FFFFFF")
    pm2 = get_icon_pixmap("home", 18, "#FFFFFF")
    assert not pm1.isNull()
    assert pm1.cacheKey() == pm2.cacheKey()


def test_collections_store_atomic_favorites_and_moved_photos(tmp_path):
    store = CollectionsStore(tmp_path)
    img1 = {"id": 1, "sha256": "abc123", "path": str(tmp_path / "a.jpg"), "status": "processed"}
    img2 = {"id": 2, "sha256": None, "path": str(tmp_path / "b.jpg"), "status": "processed"}

    assert store.toggle_favorite(img1) is True
    assert store.is_favorite(img1) is True
    assert store.favorite_count() == 1

    # Reload from disk (verifies atomic JSON write)
    reloaded = CollectionsStore(tmp_path)
    # Simulate img1 moved to a new path but keeping the same SHA-256
    moved_img1 = {"id": 1, "sha256": "abc123", "path": str(tmp_path / "sub" / "a.jpg"), "status": "processed"}
    missing_img2 = {"id": 2, "sha256": None, "path": str(tmp_path / "b.jpg"), "status": "missing"}
    resolved = reloaded.resolve_favorites([moved_img1, missing_img2])
    assert len(resolved) == 1
    assert resolved[0]["path"] == moved_img1["path"]

    # Custom album create / rename / delete / restore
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

    # Direct match by person_id
    assert store.is_person_hidden(10, {101, 102, 103}) is True

    # Simulate unprotected re-cluster assigning a new person_id=42 to overlapping faces
    assert store.is_person_hidden(42, {101, 102, 104}) is True
    assert store.is_person_hidden(99, {201, 202}) is False


def test_foundation_widgets_smoke():
    QApplication.instance() or QApplication([])
    host = QWidget()
    host.resize(800, 600)
    host.show()

    stat = StatCard("photos", "Photos", "12")
    clicked = []
    stat.clicked.connect(lambda: clicked.append(True))
    stat.set_value("24")

    stepper = StageStepper()
    stepper.set_stage(2)

    empty = EmptyStateWidget("photos", "No photos", "Pick a folder", "Select Folder")
    assert empty is not None
    toast = ToastBanner(host)
    toast.show_message("Saved", kind="success", duration_ms=50)
    assert toast.isVisible()
    toast.dismiss()
    assert not toast.isVisible()
    host.close()


def test_shell_lazy_pages_and_dashboard_states(tmp_path):
    from unittest.mock import patch
    from PIL import Image
    from autosorter.app.main_window import MainWindow
    from autosorter.core.db import Database

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.show()
    app.processEvents()

    # Only 'home' should be instantiated lazily at startup
    assert list(win._pages.keys()) == ["home"]
    home = win._pages["home"]
    assert home._hero_primary_btn.text() == "Select Folder"
    assert home._progress_card.isVisible() is False

    # Build a tiny populated library
    photos = tmp_path / "pics"
    data_dir = photos / ".autosorter"
    thumbs = data_dir / "thumbs"
    thumbs.mkdir(parents=True)
    t_path = thumbs / "t0.jpg"
    Image.new("RGB", (120, 90), (80, 120, 200)).save(t_path)

    with Database(data_dir / "library.db") as db:
        img_id = db.upsert_image(
            str(photos / "p0.jpg"), 100, 1.0, sha256="s0", thumb_path=str(t_path), status="processed"
        )
        fid = db.insert_face(img_id, 10, 10, 40, 40, 0.95, landmarks="[]", quality=0.9, thumb_path=str(t_path))
        pid = db.insert_person("Alice", b"\x00" * 512, face_count=1, cover_face_id=fid)
        db.assign_face_to_person(fid, pid)

    with patch("PySide6.QtWidgets.QFileDialog.getExistingDirectory", return_value=str(photos)):
        win._pick_photo_folder()
    app.processEvents()

    assert "1 photos" in home._hero_title.text()
    assert home._stat_photos._value_label.text() == "1"
    assert home._stat_people._value_label.text() == "1"
    assert home._people_row.count() == 1
    assert home._recent_row.count() == 1

    # Simulate scanning progress card visibility
    home.set_scanning_state(True)
    home.update_scan_progress(2, "Detecting faces", 5, 10, "5/10 images · ~5s left")
    assert home._progress_card.isVisible() is True
    assert "Stage 2/4" in home._stage_title_lbl.text()
    home.set_scanning_state(False)
    assert home._progress_card.isVisible() is False

    # Sidebar collapse toggles width cleanly
    before_w = win._sidebar.width()
    win._toggle_sidebar()
    assert win._sidebar.width() < before_w
    win._toggle_sidebar()
    assert win._sidebar.width() == before_w

    win.close()
    app.processEvents()
