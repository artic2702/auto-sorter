"""
Main application window shell for Auto-Sorter.

Calm native layout:
- 200 px sidebar with flat shade, 36 px borderless rows, monochrome outline icons,
  plain-text counts, ~10% accent selection + left accent bar, and auto-collapse < 900 px
- Quiet sidebar footer showing scan progress only while scanning
- Top bar with only a 200 ms debounced search field on the left
- Lazy-created pages in a QStackedWidget
"""

from __future__ import annotations

import gc
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from PySide6.QtCore import QByteArray, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QPixmapCache
from shiboken6 import isValid
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from autosorter import __version__
from autosorter.app.app_settings import app_settings
from autosorter.app.collections_store import CollectionsStore
from autosorter.app.library_lock import lock_library, unlock_library
from autosorter.app.icons import get_icon
from autosorter.app.theme import (
    ThemeTokens,
    apply_windows_backdrop,
    get_theme_manager,
)
from autosorter.app.widgets import ToastBanner
from autosorter.core.export import is_inside_library
from autosorter.core.perf import SpeedMode
from autosorter.logging_setup import setup_logging

if TYPE_CHECKING:
    from autosorter.core.pipeline_worker import PipelineWorker

log = logging.getLogger(__name__)

# Workers that did not stop within their shutdown timeout. A QThread must never be
# destroyed (or have its last Python reference dropped) while it is still running, so
# they are parked here -- at module level, so they outlive any one MainWindow -- until
# they have really finished. We never call QThread.terminate().
_RETIRED_WORKERS: List[QThread] = []


def _prune_retired_workers() -> None:
    """Release retired workers that have genuinely finished running."""
    for w in list(_RETIRED_WORKERS):
        if not isValid(w):
            _RETIRED_WORKERS.remove(w)
        elif not w.isRunning():
            _RETIRED_WORKERS.remove(w)
            w.deleteLater()


# How often the counts are re-read during a scan. Each refresh runs on the UI thread.
_LIVE_REFRESH_SECONDS = 2.0

_STAGE_TITLES = {
    1: "Scanning photos",
    2: "Detecting faces",
    3: "Recognizing faces",
    4: "Grouping people",
}

_STAGE_SHORT = {
    1: "Scanning",
    2: "Detecting",
    3: "Recognizing",
    4: "Grouping",
}

SIDEBAR_EXPANDED_WIDTH = 200
SIDEBAR_COLLAPSED_WIDTH = 56
AUTO_COLLAPSE_WIDTH = 900

PRIMARY_NAV_ITEMS = [
    ("home", "Home", "home", False),
    ("photos", "Photos", "photos", True),
    ("people", "People", "people", True),
    ("albums", "Albums", "albums", True),
    ("similar", "Similar", "similar", False),
    ("favorites", "Favorites", "favorites", True),
]

SECONDARY_NAV_ITEMS = [
    ("export", "Export", "export", False),
    ("settings", "Settings", "settings", False),
]


class _NavRow(QFrame):
    """36 px sidebar navigation row with left accent bar, icon, label, and optional count."""

    clicked = Signal()

    def __init__(
        self,
        key: str,
        label: str,
        icon_name: str,
        show_count: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.key = key
        self.label_text = label
        self.icon_name = icon_name
        self._active = False
        self._collapsed = False

        self.setProperty("navRow", True)
        self.setProperty("active", False)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setMinimumHeight(36)
        self.setToolTip(label)

        row = QHBoxLayout(self)
        row.setContentsMargins(4, 2, 10, 2)
        row.setSpacing(6)

        self._accent_bar = QFrame()
        self._accent_bar.setFixedSize(3, 18)
        row.addWidget(self._accent_bar)

        self._btn = QPushButton(label)
        self._btn.setProperty("role", "navBtn")
        self._btn.setProperty("active", False)
        self._btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn.clicked.connect(self.clicked.emit)
        row.addWidget(self._btn, stretch=1)

        self._count_lbl: Optional[QLabel] = None
        if show_count:
            self._count_lbl = QLabel("")
            self._count_lbl.setProperty("role", "caption")
            self._count_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            self._count_lbl.setVisible(False)
            row.addWidget(self._count_lbl)

    def set_row_enabled(self, enabled: bool, tokens: ThemeTokens) -> None:
        self.setEnabled(enabled)
        self._btn.setEnabled(enabled)
        self.setCursor(
            Qt.CursorShape.PointingHandCursor if enabled else Qt.CursorShape.ArrowCursor
        )
        self.apply_theme(tokens)

    def set_active(self, active: bool, tokens: ThemeTokens) -> None:
        self._active = active
        self.setProperty("active", active)
        self._btn.setProperty("active", active)
        self.style().unpolish(self)
        self.style().polish(self)
        self._btn.style().unpolish(self._btn)
        self._btn.style().polish(self._btn)
        self.apply_theme(tokens)

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = collapsed
        self._btn.setText("" if collapsed else self.label_text)
        if self._count_lbl is not None:
            has_val = bool(self._count_lbl.text())
            self._count_lbl.setVisible((not collapsed) and has_val)

    def keyPressEvent(self, event) -> None:
        if self.isEnabled() and event.key() in (
            Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space
        ):
            self.clicked.emit()
            return
        super().keyPressEvent(event)

    def set_count(self, count: Optional[int]) -> None:
        if self._count_lbl is None:
            return
        if count is None or count <= 0:
            self._count_lbl.setText("")
            self._count_lbl.setVisible(False)
        else:
            self._count_lbl.setText(f"{count:,}")
            self._count_lbl.setVisible(not self._collapsed)

    def apply_theme(self, tokens: ThemeTokens) -> None:
        bar_color = tokens.accent if (self._active and self.isEnabled()) else "transparent"
        self._accent_bar.setStyleSheet(
            f"background-color: {bar_color}; border-radius: 1px; border: none;"
        )
        if not self.isEnabled():
            icon_color = tokens.text_disabled
        elif self._active:
            icon_color = tokens.text_primary
        else:
            icon_color = tokens.text_secondary
        self._btn.setIcon(get_icon(self.icon_name, 16, icon_color))

    def mouseReleaseEvent(self, event) -> None:
        if not self.isEnabled():
            return
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class MainWindow(QMainWindow):
    """Main Auto-Sorter shell: 200 px sidebar, search-only top bar, lazy pages."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"Auto-Sorter {__version__}")
        self.setMinimumSize(820, 560)
        self.resize(1120, 740)

        self._theme_manager = get_theme_manager()
        self._theme_manager.apply_to_app()

        # --- Library & worker state ---
        self._photo_folder: Optional[Path] = None
        self._data_folder: Optional[Path] = None
        self._custom_data_folder: bool = False
        self._speed_mode: SpeedMode = self._load_speed_mode()
        self._pipeline_worker: Optional["PipelineWorker"] = None
        self._pipeline_connections: List[tuple[Any, Callable[..., Any]]] = []
        self._retired_workers = _RETIRED_WORKERS  # shared registry, see _stop_pipeline_and_wait
        # Deferred shutdown: while any worker thread is still running the window refuses to
        # close (see closeEvent) and a timer re-tries until they have all finished.
        self._closing_pending: bool = False
        self._close_poll_timer = QTimer(self)
        self._close_poll_timer.setInterval(100)
        self._close_poll_timer.timeout.connect(self._check_deferred_close)
        self._pipeline_running: bool = False
        self._current_stage_num: int = 0
        self._stage_start_time: float = 0.0
        self._last_live_refresh: float = 0.0
        self._library_state: Dict[str, int] = {}
        self._viewers: list = []

        self._collections = CollectionsStore(None)

        # --- Shell state ---
        self._settings = app_settings()
        self._manual_expand_narrow: bool = False
        self._sidebar_collapsed: bool = False
        self._current_page_key: str = "home"
        self._nav_rows: Dict[str, _NavRow] = {}
        self._pages: Dict[str, QWidget] = {}
        self._page_builders: Dict[str, Callable[[], QWidget]] = {}

        # Debounced search (~200 ms single-shot)
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(200)
        self._search_timer.timeout.connect(self._execute_search)

        self._build_ui()
        self._register_page_builders()
        self._restore_geometry()
        self._update_responsive_sidebar()
        self._update_nav_enabled()
        self._theme_manager.theme_changed.connect(self._on_theme_changed)
        self._on_theme_changed(self._theme_manager.tokens)

        self.navigate_to("home")

    # ==================================================================
    # Shell Construction
    # ==================================================================

    def _build_ui(self) -> None:
        root_host = QWidget()
        self.setCentralWidget(root_host)

        root_layout = QHBoxLayout(root_host)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # --- Left Sidebar (200 px) ---
        self._sidebar = QFrame()
        self._sidebar.setObjectName("Sidebar")
        self._sidebar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._sidebar.setFixedWidth(SIDEBAR_EXPANDED_WIDTH)

        sb_layout = QVBoxLayout(self._sidebar)
        sb_layout.setContentsMargins(8, 14, 8, 12)
        sb_layout.setSpacing(2)

        # Header: small semibold app name (collapse button shown only when < 900 px)
        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(10, 2, 6, 10)
        brand_row.setSpacing(6)

        self._brand_label = QLabel("Auto-Sorter")
        self._brand_label.setProperty("role", "sectionTitle")
        brand_row.addWidget(self._brand_label, stretch=1)

        self._collapse_btn = QPushButton()
        self._collapse_btn.setProperty("variant", "icon")
        self._collapse_btn.setFixedSize(28, 28)
        self._collapse_btn.setToolTip("Toggle sidebar")
        self._collapse_btn.clicked.connect(self._toggle_narrow_sidebar)
        self._collapse_btn.setVisible(False)
        brand_row.addWidget(self._collapse_btn)

        sb_layout.addLayout(brand_row)

        for key, label, icon_name, show_count in PRIMARY_NAV_ITEMS:
            row = _NavRow(key, label, icon_name, show_count=show_count)
            row.clicked.connect(lambda k=key: self.navigate_to(k))
            self._nav_rows[key] = row
            sb_layout.addWidget(row)

        sb_layout.addStretch(1)

        # Quiet scan indicator in sidebar footer (visible only while scanning)
        self._sidebar_scan_box = QWidget()
        scan_box_layout = QVBoxLayout(self._sidebar_scan_box)
        scan_box_layout.setContentsMargins(10, 6, 10, 8)
        scan_box_layout.setSpacing(6)

        self._sidebar_scan_label = QLabel("Scanning...")
        self._sidebar_scan_label.setProperty("role", "caption")
        scan_box_layout.addWidget(self._sidebar_scan_label)

        self._sidebar_scan_bar = QProgressBar()
        self._sidebar_scan_bar.setRange(0, 0)
        scan_box_layout.addWidget(self._sidebar_scan_bar)

        self._sidebar_scan_box.setVisible(False)
        sb_layout.addWidget(self._sidebar_scan_box)

        divider = QFrame()
        divider.setObjectName("SidebarDivider")
        divider.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        divider.setFrameShape(QFrame.Shape.NoFrame)
        divider.setFixedHeight(1)
        sb_layout.addWidget(divider)
        sb_layout.addSpacing(4)

        for key, label, icon_name, show_count in SECONDARY_NAV_ITEMS:
            row = _NavRow(key, label, icon_name, show_count=show_count)
            row.clicked.connect(lambda k=key: self.navigate_to(k))
            self._nav_rows[key] = row
            sb_layout.addWidget(row)

        root_layout.addWidget(self._sidebar)

        # --- Right Area (Search-only Top Bar + Stacked Content) ---
        right_col = QWidget()
        right_col.setObjectName("AppContentArea")
        right_layout = QVBoxLayout(right_col)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        self._topbar = QFrame()
        self._topbar.setObjectName("TopBar")
        self._topbar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        tb_layout = QHBoxLayout(self._topbar)
        tb_layout.setContentsMargins(24, 10, 24, 10)
        tb_layout.setSpacing(12)

        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("Search people or albums")
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.setMaximumWidth(340)
        self._search_edit.setMinimumWidth(180)
        self._search_edit.setToolTip("Search discovered people and albums")
        self._search_edit.textChanged.connect(self._on_search_text_changed)
        self._search_edit.returnPressed.connect(self._execute_search)
        tb_layout.addWidget(self._search_edit, stretch=1)
        tb_layout.addStretch(2)

        right_layout.addWidget(self._topbar)

        self._stack = QStackedWidget()
        right_layout.addWidget(self._stack, stretch=1)

        root_layout.addWidget(right_col, stretch=1)

        self._toast = ToastBanner(self)

    # ==================================================================
    # Lazy Page Registration & Navigation
    # ==================================================================

    def _register_page_builders(self) -> None:
        self._page_builders = {
            "home": self._build_home_page,
            "photos": self._build_photos_page,
            "people": self._build_people_page,
            "albums": self._build_albums_page,
            "similar": self._build_similar_page,
            "favorites": self._build_favorites_page,
            "export": self._build_export_page,
            "settings": self._build_settings_page,
        }

    def _build_home_page(self) -> QWidget:
        from autosorter.app.dashboard_page import DashboardPage

        page = DashboardPage(self)
        page.select_folder_requested.connect(self._pick_photo_folder)
        page.scan_requested.connect(self._on_primary_scan_action)
        page.cancel_requested.connect(self._cancel_pipeline)
        page.navigate_requested.connect(self.navigate_to)
        page.person_activated.connect(self._jump_to_person)
        page.photo_activated.connect(self._open_photo_viewer)
        return page

    def _build_photos_page(self) -> QWidget:
        from autosorter.app.photos_page import PhotosPage

        return PhotosPage(self)

    def _build_people_page(self) -> QWidget:
        from autosorter.app.people_panel import PeoplePanel

        return PeoplePanel(self._data_folder, main_window=self)

    def _build_albums_page(self) -> QWidget:
        from autosorter.app.albums_panel import AlbumsPanel

        return AlbumsPanel(self._data_folder, main_window=self)

    def _build_similar_page(self) -> QWidget:
        from autosorter.app.similar_panel import SimilarPanel

        return SimilarPanel(self._data_folder, main_window=self)

    def _build_favorites_page(self) -> QWidget:
        from autosorter.app.photos_page import FavoritesPage

        return FavoritesPage(self)

    def _build_export_page(self) -> QWidget:
        from autosorter.app.export_page import ExportPage

        return ExportPage(self)

    def _build_settings_page(self) -> QWidget:
        from autosorter.app.settings_page import SettingsPage

        return SettingsPage(self)

    def _get_or_create_page(self, key: str) -> QWidget:
        if key in self._pages:
            return self._pages[key]
        page = self._page_builders[key]()
        self._pages[key] = page
        self._stack.addWidget(page)
        return page

    def navigate_to(self, key: str) -> None:
        if key not in self._page_builders:
            return

        old_key = self._current_page_key
        if old_key != key and old_key in self._pages:
            old_page = self._pages[old_key]
            if hasattr(old_page, "on_hide"):
                try:
                    old_page.on_hide()
                except Exception:
                    pass

        page = self._get_or_create_page(key)
        self._stack.setCurrentWidget(page)
        self._current_page_key = key
        page.setFocus()

        tokens = self._theme_manager.tokens
        for row_key, row in self._nav_rows.items():
            row.set_active(row_key == key, tokens)

        if hasattr(page, "refresh"):
            try:
                page.refresh()
            except Exception:
                log.exception("Failed to refresh page '%s'", key)

    # ==================================================================
    # Responsive Sidebar & Theming
    # ==================================================================

    def _toggle_narrow_sidebar(self) -> None:
        self._manual_expand_narrow = not self._manual_expand_narrow
        self._update_responsive_sidebar()

    def _update_responsive_sidebar(self) -> None:
        is_narrow = self.width() < AUTO_COLLAPSE_WIDTH
        self._collapse_btn.setVisible(is_narrow)
        if not is_narrow:
            self._manual_expand_narrow = False
            collapsed = False
        else:
            collapsed = not self._manual_expand_narrow

        self._sidebar_collapsed = collapsed
        self._sidebar.setFixedWidth(
            SIDEBAR_COLLAPSED_WIDTH if collapsed else SIDEBAR_EXPANDED_WIDTH
        )
        self._brand_label.setVisible(not collapsed)
        self._sidebar_scan_box.setVisible(self._pipeline_running and not collapsed)
        for row in self._nav_rows.values():
            row.set_collapsed(collapsed)

    def _update_nav_enabled(self) -> None:
        has_folder = self._photo_folder is not None
        tokens = self._theme_manager.tokens
        for key, row in self._nav_rows.items():
            enabled = True if key in ("home", "settings") else has_folder
            row.set_row_enabled(enabled, tokens)

    def _on_theme_changed(self, tokens: ThemeTokens) -> None:
        apply_windows_backdrop(self, tokens.is_dark)
        self._collapse_btn.setIcon(get_icon("sidebar", 16, tokens.text_secondary))
        for row in self._nav_rows.values():
            row.apply_theme(tokens)

    # ==================================================================
    # Search (200 ms Debounced)
    # ==================================================================

    def _on_search_text_changed(self, _text: str) -> None:
        if not self._search_edit.text().strip():
            self._search_timer.stop()
            return
        self._search_timer.start()

    def _execute_search(self) -> None:
        query = self._search_edit.text().strip().lower()
        if not query:
            return
        if self._data_folder is None:
            self.show_toast("Choose a photo folder first to search.")
            return

        db_path = self._data_folder / "library.db"
        matches_people: List[Any] = []
        if db_path.is_file():
            try:
                from autosorter.core.db import Database

                with Database(db_path) as db:
                    face_ids_map = (
                        db.get_person_face_ids_map()
                        if self._collections.list_hidden_people()
                        else {}
                    )
                    for p in db.get_all_persons():
                        if self._collections.is_person_hidden(
                            p["id"], face_ids_map.get(p["id"])
                        ):
                            continue
                        if query in p["display_name"].lower():
                            matches_people.append(p)
            except Exception:
                pass

        smart_albums = [
            ("group", "Group Photos"),
            ("unknown", "Unassigned Faces"),
            ("docs", "Text & Documents"),
        ]
        matches_albums = [
            (aid, title) for aid, title in smart_albums if query in title.lower()
        ]
        for alb in self._collections.list_albums():
            if query in alb["name"].lower():
                matches_albums.append((alb["id"], alb["name"]))

        menu = QMenu(self)
        if not matches_people and not matches_albums:
            empty_act = menu.addAction(f'No matches for "{query}"')
            empty_act.setEnabled(False)
        else:
            if matches_people:
                hdr = menu.addAction("People")
                hdr.setEnabled(False)
                for p in matches_people[:8]:
                    act = QAction(
                        f"{p['display_name']} ({p['face_count']})", menu
                    )
                    act.triggered.connect(
                        lambda _c=False, pid=p["id"]: self._jump_to_person(pid)
                    )
                    menu.addAction(act)
            if matches_albums:
                if matches_people:
                    menu.addSeparator()
                hdr = menu.addAction("Albums")
                hdr.setEnabled(False)
                for _aid, title in matches_albums[:6]:
                    act = QAction(title, menu)
                    act.triggered.connect(lambda _c=False: self.navigate_to("albums"))
                    menu.addAction(act)

        pos = self._search_edit.mapToGlobal(self._search_edit.rect().bottomLeft())
        menu.exec(pos)

    def _jump_to_person(self, person_id: int) -> None:
        self.navigate_to("people")
        page = self._pages.get("people")
        if page is not None and hasattr(page, "open_person"):
            page.open_person(person_id)

    # ==================================================================
    # Folder Selection & Library Summary
    # ==================================================================

    @property
    def photo_folder(self) -> Optional[Path]:
        return self._photo_folder

    @property
    def data_folder(self) -> Optional[Path]:
        return self._data_folder

    @property
    def collections_store(self) -> CollectionsStore:
        return self._collections

    @property
    def library_state(self) -> Dict[str, int]:
        return dict(self._library_state)

    @property
    def speed_mode(self) -> SpeedMode:
        return self._speed_mode

    def set_speed_mode(self, mode: SpeedMode) -> None:
        self._speed_mode = mode
        self._settings.setValue("pipeline/speed_mode", mode.value)

    def _load_speed_mode(self) -> SpeedMode:
        val = str(
            app_settings().value("pipeline/speed_mode", "normal")
        ).lower()
        for mode in SpeedMode:
            if mode.value == val:
                return mode
        return SpeedMode.NORMAL

    def _pick_photo_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose photo folder")
        if not folder:
            return
        self.set_photo_folder(Path(folder))

    def set_photo_folder(self, folder: Path) -> None:
        data_folder = self._data_folder if self._custom_data_folder else folder / ".autosorter"
        if not self._reserve_library(data_folder):
            return
        self._stop_pipeline_and_wait()
        self._photo_folder = folder
        self._data_folder = data_folder
        setup_logging(self._data_folder)
        self._collections.set_data_folder(self._data_folder)

        self._save_library_paths()
        self._update_nav_enabled()
        self._reset_views()
        self._update_library_summary()
        self._show_collections_warning()

    def _reserve_library(self, data_folder: Path) -> bool:
        """Get data_folder ready for use, or tell the user why it can't be opened."""
        try:
            data_folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            log.exception("Could not create data folder %s", data_folder)
            message = f"Can't use {data_folder}. Check that the drive is connected and writable."
        else:
            if lock_library(data_folder):
                return True
            message = (
                "This library is already open in another Auto-Sorter window or on another "
                "computer. Close it there first."
            )
        self.show_toast(message, kind="error", duration_ms=10000)
        return False

    def _save_library_paths(self) -> None:
        self._settings.setValue("library/photo_folder", str(self._photo_folder or ""))
        # Only a data folder the user chose; the default one follows the photo folder.
        custom = self._data_folder if self._custom_data_folder else None
        self._settings.setValue("library/data_folder", str(custom or ""))

    def restore_last_library(self) -> None:
        """Reopen the folders used last time. Called once at startup."""
        photo_saved = self._settings.value("library/photo_folder", "")
        data_saved = self._settings.value("library/data_folder", "")
        if data_saved:
            # Set even if it is unavailable right now, so that picking a photo folder does not
            # silently start a second, empty library inside it.
            self._custom_data_folder = True
            self._data_folder = Path(data_saved)
        if not photo_saved:
            return

        # The photos may be offline while the index is not: with a custom data folder the
        # library can still be browsed. Without its index there is nothing to open.
        photo_folder = Path(photo_saved)
        index_folder = Path(data_saved) if data_saved else photo_folder
        if index_folder.is_dir():
            self.set_photo_folder(photo_folder)
        missing = next((f for f in (index_folder, photo_folder) if not f.is_dir()), None)
        if missing is not None:
            self.show_toast(
                f"Can't open {missing}. Connect the drive and restart Auto-Sorter, "
                "or choose another folder.",
                kind="error",
                duration_ms=10000,
            )

    def pick_export_folder(self, title: str) -> Optional[Path]:
        """Ask where to export to. Returns None if cancelled or the folder is not suitable."""
        folder = QFileDialog.getExistingDirectory(self, title)
        if not folder:
            return None
        if is_inside_library(Path(folder), self._photo_folder):
            self.show_toast(
                "Choose a destination outside your photo folder so exported copies "
                "aren't scanned again.",
                kind="error",
                duration_ms=6000,
            )
            return None
        return Path(folder)

    def _pick_data_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select data storage folder")
        if not folder or not self._reserve_library(Path(folder)):
            return
        self._stop_pipeline_and_wait()
        self._custom_data_folder = True
        self._data_folder = Path(folder)
        setup_logging(self._data_folder)
        self._collections.set_data_folder(self._data_folder)
        self._save_library_paths()
        self._reset_views()
        self._update_library_summary()
        self._show_collections_warning()

    def _show_collections_warning(self) -> None:
        if self._collections.load_warning:
            self.show_toast(self._collections.load_warning, kind="error", duration_ms=10000)

    def _reset_views(self) -> None:
        for viewer in list(self._viewers):
            try:
                viewer.close()
            except Exception:
                pass
        self._viewers.clear()
        QPixmapCache.clear()

        for page in self._pages.values():
            if hasattr(page, "on_folder_changed"):
                try:
                    page.on_folder_changed()
                except Exception:
                    pass

    def _update_library_summary(self) -> None:
        if self._data_folder is None:
            self._library_state = {}
            self._update_sidebar_counts(None)
            self._refresh_current_page()
            return

        db_path = self._data_folder / "library.db"
        if not db_path.is_file():
            self._library_state = {}
            self._update_sidebar_counts(None)
            self._refresh_current_page()
            return

        try:
            from autosorter.core.db import Database

            with Database(db_path) as db:
                state, counts = self._read_library_counts(db)
                counts["favorites"] = 0
                if self._collections.favorite_count():  # loading every photo is only needed then
                    counts["favorites"] = self._collections.favorite_count(
                        db.get_all_images_with_thumbs()
                    )
            self._library_state = state
            self._update_sidebar_counts(counts)
        except Exception:
            log.exception("Failed to read library state")
            self._library_state = {}
            self._update_sidebar_counts(None)

        self._refresh_current_page()

    def _read_library_counts(self, db: Any) -> tuple[Dict[str, Any], Dict[str, int]]:
        """Return (library state, sidebar counts without favorites) using cheap queries only."""
        state = db.get_pipeline_state()
        face_ids_map = (
            db.get_person_face_ids_map() if self._collections.list_hidden_people() else None
        )
        visible_persons, _hidden = self._collections.filter_visible_persons(
            db.get_all_persons(), face_ids_map
        )
        state["visible_persons"] = len(visible_persons)
        return state, {
            "photos": state["total"],
            "people": len(visible_persons),
            "albums": db.count_smart_albums() + len(self._collections.list_albums()),
        }

    def _update_sidebar_counts(self, counts: Optional[Dict[str, int]]) -> None:
        """Show counts, leaving rows that are not in it as they are. None clears all of them."""
        for key in ("photos", "people", "albums", "favorites"):
            row = self._nav_rows.get(key)
            if row is not None and (counts is None or key in counts):
                row.set_count(counts[key] if counts else None)

    def _refresh_current_page(self) -> None:
        page = self._pages.get(self._current_page_key)
        if page is not None and hasattr(page, "refresh"):
            try:
                page.refresh()
            except Exception:
                log.exception("Failed refreshing current page")

    # ==================================================================
    # Pipeline Control & Progress (with ETA)
    # ==================================================================

    def _on_primary_scan_action(self) -> None:
        if self._pipeline_running:
            self._cancel_pipeline()
        elif self._photo_folder is None:
            self._pick_photo_folder()
        else:
            self._start_pipeline()

    def _start_pipeline(self) -> None:
        if self._photo_folder is None or self._data_folder is None or self._pipeline_running:
            return
        # Checked here too (not only in the worker) because setup_logging below would otherwise
        # create an empty .autosorter folder where the missing photo folder used to be.
        if not self._photo_folder.is_dir():
            self.show_toast(
                "The photo folder can't be opened. Check that the drive is connected.",
                kind="error",
                duration_ms=6000,
            )
            return
        from autosorter.core.pipeline_worker import PipelineWorker

        # A previous worker may still be winding down (e.g. it emitted its result signal
        # but is still closing its database). Never overwrite the only reference to a
        # running QThread: park it in the retired registry instead.
        self._disconnect_pipeline_worker()
        if self._pipeline_worker is not None:
            if self._pipeline_worker.isRunning():
                _RETIRED_WORKERS.append(self._pipeline_worker)
            elif isValid(self._pipeline_worker):
                self._pipeline_worker.deleteLater()
            self._pipeline_worker = None
        _prune_retired_workers()
        if any(isValid(w) and w.isRunning() for w in _RETIRED_WORKERS):
            self.show_toast("The previous scan is still stopping. Please try again in a moment.")
            return

        # Collect stale Qt wrappers here, on the GUI thread, so the cyclic GC never has to
        # finalise them from a detection worker thread.
        gc.collect()

        setup_logging(self._data_folder)
        self._pipeline_worker = PipelineWorker(
            self._photo_folder,
            self._data_folder,
            speed_mode=self._speed_mode,
        )
        self._connect_pipeline_worker(self._pipeline_worker)

        self._pipeline_running = True
        self._current_stage_num = 1
        self._stage_start_time = time.monotonic()
        self._last_live_refresh = 0.0

        self._sidebar_scan_box.setVisible(not self._sidebar_collapsed)
        self._sidebar_scan_bar.setRange(0, 0)
        self._sidebar_scan_label.setText("Scanning...")

        home = self._pages.get("home")
        if home is not None and hasattr(home, "set_scanning_state"):
            home.set_scanning_state(True)
            home.update_scan_progress(1, _STAGE_TITLES[1], 0, 0, "")

        self._pipeline_worker.start(QThread.Priority.LowPriority)

    def _connect_pipeline_worker(self, worker: Any) -> None:
        """Wire a scan worker's signals with its identity bound into each callback."""
        self._disconnect_pipeline_worker()
        connections: List[tuple[Any, Callable[..., Any]]] = [
            (
                worker.stage_changed,
                lambda name, num, total, w=worker: self._on_stage_changed(
                    name, num, total, _worker=w
                ),
            ),
            (
                worker.progress,
                lambda done, total, detail, w=worker: self._on_pipeline_progress(
                    done, total, detail, _worker=w
                ),
            ),
            (
                worker.pipeline_finished,
                lambda summary, w=worker: self._on_pipeline_finished(
                    summary, _worker=w
                ),
            ),
            (
                worker.error,
                lambda message, w=worker: self._on_pipeline_error(
                    message, _worker=w
                ),
            ),
        ]
        for sig, cb in connections:
            sig.connect(cb)
        self._pipeline_connections = connections

    def _disconnect_pipeline_worker(self) -> None:
        """Detach tracked pipeline signal callbacks cleanly."""
        for sig, cb in self._pipeline_connections:
            try:
                sig.disconnect(cb)
            except (RuntimeError, TypeError):
                pass
        self._pipeline_connections = []

    def _cancel_pipeline(self) -> None:
        if self._pipeline_worker is not None:
            self._pipeline_worker.cancel()
        self._sidebar_scan_label.setText("Stopping...")

    def _stop_pipeline_and_wait(self, timeout_ms: int = 5000) -> bool:
        """Cancel a running scan and wait for its thread to exit.

        Returns True if the worker has stopped. If it does not stop within ``timeout_ms``
        it is NOT terminated and its reference is NOT dropped: it is parked in the retired
        registry until it really finishes, and False is returned.
        """
        # Detach tracked connections first so a dying scan can no longer touch (new) library state.
        self._disconnect_pipeline_worker()
        worker = self._pipeline_worker
        if worker is None:
            self._pipeline_running = False
            return True

        self._pipeline_running = False
        self._sidebar_scan_box.setVisible(False)
        home = self._pages.get("home")
        if home is not None and hasattr(home, "set_scanning_state"):
            home.set_scanning_state(False)

        worker.cancel()
        stopped = (not worker.isRunning()) or worker.wait(timeout_ms)
        self._pipeline_worker = None
        if stopped:
            if isValid(worker):
                worker.deleteLater()
            return True

        log.warning("Scan worker did not stop within %d ms; keeping it until it finishes", timeout_ms)
        _RETIRED_WORKERS.append(worker)
        return False

    def _is_stale_pipeline_signal(self, worker: Any = None) -> bool:
        """True when the signal came from a worker that is no longer the active scan.

        Signals a scan worker queued before it was stopped (folder switch, close) can still
        be delivered after disconnect(); Qt's sender() is None once disconnected, so the
        worker identity bound by _connect_pipeline_worker is checked first.
        """
        if not isValid(self):
            return True
        if worker is not None:
            return worker is not self._pipeline_worker
        sender = self.sender()
        return sender is not None and sender is not self._pipeline_worker

    def _on_stage_changed(
        self,
        _stage_name: str,
        stage_num: int,
        _total_stages: int,
        *,
        _worker: Any = None,
    ) -> None:
        if self._is_stale_pipeline_signal(_worker):
            return
        self._current_stage_num = stage_num
        self._stage_start_time = time.monotonic()
        short = _STAGE_SHORT.get(stage_num, "Processing")
        title = _STAGE_TITLES.get(stage_num, "Processing")

        self._sidebar_scan_bar.setRange(0, 0)
        self._sidebar_scan_label.setText(f"{short}...")

        self._refresh_live_counts(force=True)
        home = self._pages.get("home")
        if home is not None and hasattr(home, "update_scan_progress"):
            home.update_scan_progress(stage_num, title, 0, 0, "")

    def _on_pipeline_progress(
        self, done: int, total: int, _detail: str, *, _worker: Any = None
    ) -> None:
        if self._is_stale_pipeline_signal(_worker):
            return
        short = _STAGE_SHORT.get(self._current_stage_num, "Processing")
        title = _STAGE_TITLES.get(self._current_stage_num, "Processing")
        eta_text = self._format_eta(done, total)

        if total > 0:
            pct = int(round((done / total) * 100))
            self._sidebar_scan_bar.setRange(0, total)
            self._sidebar_scan_bar.setValue(done)
            self._sidebar_scan_label.setText(f"{short} · {pct}%")
        else:
            self._sidebar_scan_bar.setRange(0, 0)
            self._sidebar_scan_label.setText(f"{short}...")

        self._refresh_live_counts(force=False)
        home = self._pages.get("home")
        if home is not None and hasattr(home, "update_scan_progress"):
            home.update_scan_progress(
                self._current_stage_num, title, done, total, eta_text
            )

    def _refresh_live_counts(self, force: bool = False) -> None:
        """Update sidebar & Home summary counts live during a scan (throttled)."""
        if self._data_folder is None:
            return
        now = time.monotonic()
        if not force and (now - self._last_live_refresh) < _LIVE_REFRESH_SECONDS:
            return
        db_path = self._data_folder / "library.db"
        if not db_path.is_file():
            return
        self._last_live_refresh = now
        try:
            from autosorter.core.db import Database

            with Database(db_path) as db:
                state, counts = self._read_library_counts(db)
            self._library_state = state
            self._update_sidebar_counts(counts)  # scanning does not change favorites
            home = self._pages.get("home")
            if home is not None and hasattr(home, "update_live_summary"):
                home.update_live_summary()
        except Exception:
            log.warning("Could not refresh live counts", exc_info=True)

    def _format_eta(self, done: int, total: int) -> str:
        if total <= 0 or done < 3:
            return ""
        elapsed = time.monotonic() - self._stage_start_time
        if elapsed < 0.8:
            return ""
        remaining = max(0.0, (elapsed / done) * (total - done))
        secs = int(round(remaining))
        if secs < 60:
            return f"about {secs} s left"
        mins, rem = divmod(secs, 60)
        return f"about {mins} m {rem} s left"

    def _wait_for_pipeline_thread(self, timeout_ms: int = 500) -> None:
        """Let run() finish its `finally: db.close()` before the UI reopens library.db.

        The result signal is emitted from inside run(); the worker reference is kept (it is
        released when the thread is idle, by _start_pipeline/_stop_pipeline_and_wait).
        """
        worker = self._pipeline_worker
        if worker is not None and worker.isRunning():
            worker.wait(timeout_ms)

    def _on_pipeline_finished(self, summary: dict, *, _worker: Any = None) -> None:
        if self._is_stale_pipeline_signal(_worker):
            return
        self._pipeline_running = False
        self._wait_for_pipeline_thread()
        self._sidebar_scan_box.setVisible(False)
        QPixmapCache.clear()  # photos that were edited have a new thumbnail under the same name

        home = self._pages.get("home")
        if home is not None and hasattr(home, "set_scanning_state"):
            home.set_scanning_state(False)

        self._update_library_summary()

        if summary.get("cancelled"):
            self.show_toast("Scan paused.")
        else:
            new_cnt = summary.get("files_new", 0)
            people_cnt = summary.get("persons_found", 0)
            if new_cnt or people_cnt:
                self.show_toast(
                    f"Scan finished: {new_cnt} new photos, {people_cnt} people."
                )
            else:
                self.show_toast("Library is up to date.")

    def _on_pipeline_error(self, message: str, *, _worker: Any = None) -> None:
        if self._is_stale_pipeline_signal(_worker):
            return
        self._pipeline_running = False
        self._wait_for_pipeline_thread()
        self._sidebar_scan_box.setVisible(False)

        home = self._pages.get("home")
        if home is not None and hasattr(home, "set_scanning_state"):
            home.set_scanning_state(False)

        self.show_toast(f"Scan paused: {message}", kind="error")

    # ==================================================================
    # Photo Viewer & Toasts
    # ==================================================================

    def _open_photo_viewer(
        self, image_row: Any, image_list: Optional[List[Any]] = None
    ) -> None:
        if self._data_folder is None:
            return
        db_path = self._data_folder / "library.db"
        if not db_path.is_file():
            return
        from autosorter.core.db import Database

        with Database(db_path) as db:
            faces = db.get_faces_for_image(image_row["id"])

        from autosorter.app.photo_viewer import PhotoViewer

        viewer = PhotoViewer(
            image_row["path"],
            faces,
            data_folder=self._data_folder,
            image_list=image_list,
            collections_store=self._collections,
            on_favorite_changed=self._update_library_summary,
            on_person_clicked=self._jump_to_person,
        )
        viewer.changed.connect(self._refresh_current_page)
        viewer.closed.connect(lambda v=viewer: self._on_viewer_closed(v))
        viewer.show()
        self._viewers.append(viewer)

    def _on_viewer_closed(self, viewer: Any) -> None:
        """Forget a closed PhotoViewer so closed windows don't pile up in self._viewers."""
        if viewer in self._viewers:
            self._viewers.remove(viewer)
        if isValid(viewer):
            viewer.deleteLater()

    def show_toast(
        self,
        message: str,
        kind: str = "info",
        duration_ms: int = 4000,
        undo_callback: Optional[Callable[[], None]] = None,
        action_text: str = "Undo",
    ) -> None:
        self._toast.show_message(
            message,
            kind=kind,
            duration_ms=duration_ms,
            undo_callback=undo_callback,
            action_text=action_text,
        )

    # ==================================================================
    # Geometry & Lifecycle
    # ==================================================================

    def _restore_geometry(self) -> None:
        geom = self._settings.value("ui/geometry")
        if isinstance(geom, QByteArray) and not geom.isEmpty():
            self.restoreGeometry(geom)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        apply_windows_backdrop(self, self._theme_manager.tokens.is_dark)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_responsive_sidebar()
        if hasattr(self, "_toast") and self._toast.isVisible():
            self._toast.reposition()

    def _has_running_workers(self) -> bool:
        """True if any background thread (scan, bulk copy, export, retired) is still running."""
        _prune_retired_workers()
        candidates: list = [self._pipeline_worker, *_RETIRED_WORKERS]
        # Only look at modules that were actually imported (pages are created lazily).
        export_mod = sys.modules.get("autosorter.app.export_page")
        if export_mod is not None:
            export_mod._prune_retired_workers()
            candidates.extend(export_mod._RETIRED_EXPORT_WORKERS)
        photos_mod = sys.modules.get("autosorter.app.photos_page")
        if photos_mod is not None:
            photos_mod._prune_retired_exports()
            candidates.extend(photos_mod._RETIRED_EXPORT_WORKERS)
        exp = self._pages.get("export")
        if exp is not None:
            candidates.append(getattr(exp, "_worker", None))
        for key in ("photos", "favorites", "people"):
            page = self._pages.get(key)
            if page is not None:
                candidates.append(getattr(page, "_export_worker", None))
        albums = self._pages.get("albums")
        if albums is not None:
            candidates.append(getattr(albums, "_recheck_worker", None))
        return any(w is not None and isValid(w) and w.isRunning() for w in candidates)

    def _check_deferred_close(self) -> None:
        """Timer slot: finish a postponed close once every worker thread has ended."""
        if not self._has_running_workers():
            self._close_poll_timer.stop()
            self._closing_pending = False
            self.close()

    def closeEvent(self, event) -> None:
        self._settings.setValue("ui/geometry", self.saveGeometry())
        if self._closing_pending:
            if self._has_running_workers():
                event.ignore()  # still waiting; a repeated Close click must not block again
                return
            self._close_poll_timer.stop()
            self._closing_pending = False
        # Ask every background worker to stop, without ever terminating a thread.
        self._stop_pipeline_and_wait()
        for key in ("photos", "favorites", "people"):
            page = self._pages.get(key)
            if page is not None and hasattr(page, "stop_export"):
                page.stop_export()
        exp = self._pages.get("export")
        if exp is not None and hasattr(exp, "_cancel_export"):
            try:
                exp._cancel_export()
                exp._cleanup_worker()
            except Exception:
                pass
        if self._has_running_workers():
            # A worker is still busy (e.g. copying one large file). Letting the event loop
            # exit now would destroy a running QThread at interpreter shutdown (a fatal Qt
            # abort), and we never terminate threads. So keep the window open, poll, and
            # close automatically as soon as every worker has really finished.
            self._closing_pending = True
            self.show_toast("Finishing the current task before closing...", duration_ms=8000)
            self._close_poll_timer.start()
            event.ignore()
            return
        self._close_poll_timer.stop()
        for viewer in list(self._viewers):
            try:
                viewer.close()
            except Exception:
                pass
        self._viewers.clear()
        unlock_library()
        super().closeEvent(event)
