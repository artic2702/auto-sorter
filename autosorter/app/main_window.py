"""
Main application window shell for Auto-Sorter.

Provides:
- Collapsible left sidebar with icon + label items and active accent pill
- Top bar with 200 ms debounced search (people & albums), Scan button, and status pill
- Lazy-created pages inside a QStackedWidget to keep idle RAM low
- Persistent window geometry, sidebar state, and theme via QSettings
- Non-blocking toast notifications and pipeline orchestration with ETA
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import QByteArray, QSettings, Qt, QThread, QTimer
from PySide6.QtGui import QAction, QPixmapCache
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from autosorter import __version__
from autosorter.app.collections_store import CollectionsStore
from autosorter.app.icons import get_icon, get_icon_pixmap
from autosorter.app.theme import (
    ThemeTokens,
    apply_windows_backdrop,
    get_theme_manager,
)
from autosorter.app.widgets import EmptyStateWidget, ToastBanner
from autosorter.core.db import Database
from autosorter.core.perf import SpeedMode
from autosorter.core.pipeline_worker import PipelineWorker
from autosorter.logging_setup import setup_logging

log = logging.getLogger(__name__)

# Plain-language stage titles (no jargon like embedding/clustering)
_STAGE_TITLES = {
    1: "Scanning photos",
    2: "Detecting faces",
    3: "Recognizing faces",
    4: "Grouping people",
}

SIDEBAR_EXPANDED_WIDTH = 212
SIDEBAR_COLLAPSED_WIDTH = 64

PRIMARY_NAV_ITEMS = [
    ("home", "Home", "home"),
    ("photos", "Photos", "photos"),
    ("people", "People", "people"),
    ("albums", "Albums", "albums"),
    ("similar", "Similar", "similar"),
    ("favorites", "Favorites", "favorites"),
]

SECONDARY_NAV_ITEMS = [
    ("export", "Export", "export"),
    ("settings", "Settings", "settings"),
]


class _LazyPlaceholderPage(QWidget):
    """Lightweight placeholder for pages implemented in later steps."""

    def __init__(
        self,
        icon_name: str,
        title: str,
        description: str,
        action_text: Optional[str] = None,
        on_action: Optional[Callable[[], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)

        hdr = QLabel(title)
        hdr.setProperty("role", "pageTitle")
        layout.addWidget(hdr)

        empty = EmptyStateWidget(icon_name, title, description, action_text)
        if on_action is not None:
            empty.action_triggered.connect(on_action)
        layout.addWidget(empty, stretch=1)


class MainWindow(QMainWindow):
    """Main Auto-Sorter shell with collapsible sidebar, top bar, and lazy pages."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"Auto-Sorter {__version__}")
        self.setMinimumSize(900, 600)
        self.resize(1120, 740)

        self._theme_manager = get_theme_manager()
        self._theme_manager.apply_to_app()

        # --- Library & worker state ---
        self._photo_folder: Optional[Path] = None
        self._data_folder: Optional[Path] = None
        self._custom_data_folder: bool = False
        self._speed_mode: SpeedMode = self._load_speed_mode()
        self._pipeline_worker: Optional[PipelineWorker] = None
        self._pipeline_running: bool = False
        self._current_stage_num: int = 0
        self._stage_start_time: float = 0.0
        self._library_state: Dict[str, int] = {}
        self._viewers: list = []

        self._collections = CollectionsStore(None)

        # --- Shell UI state ---
        self._settings = QSettings("AutoSorter", "Auto-Sorter")
        self._sidebar_collapsed: bool = bool(
            self._settings.value("ui/sidebar_collapsed", False, type=bool)
        )
        self._current_page_key: str = "home"
        self._nav_buttons: Dict[str, QPushButton] = {}
        self._pages: Dict[str, QWidget] = {}
        self._page_builders: Dict[str, Callable[[], QWidget]] = {}

        # Debounce timer for search box (~200 ms, single-shot so zero idle CPU)
        self._search_timer = QTimer(self)
        self._search_timer.setSingleShot(True)
        self._search_timer.setInterval(200)
        self._search_timer.timeout.connect(self._execute_search)

        self._build_ui()
        self._register_page_builders()
        self._restore_geometry()
        self._apply_sidebar_state()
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

        # --- Left Collapsible Sidebar ---
        self._sidebar = QFrame()
        self._sidebar.setObjectName("Sidebar")
        self._sidebar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        sb_layout = QVBoxLayout(self._sidebar)
        sb_layout.setContentsMargins(10, 14, 10, 14)
        sb_layout.setSpacing(6)

        # Brand + Collapse button row
        brand_row = QHBoxLayout()
        brand_row.setContentsMargins(4, 0, 4, 8)
        brand_row.setSpacing(8)

        self._brand_icon = QLabel()
        self._brand_icon.setFixedSize(26, 26)
        self._brand_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        brand_row.addWidget(self._brand_icon)

        self._brand_label = QLabel("Auto-Sorter")
        self._brand_label.setProperty("role", "sectionTitle")
        brand_row.addWidget(self._brand_label, stretch=1)

        self._collapse_btn = QPushButton()
        self._collapse_btn.setProperty("variant", "icon")
        self._collapse_btn.setFixedSize(30, 30)
        self._collapse_btn.setToolTip("Collapse sidebar")
        self._collapse_btn.clicked.connect(self._toggle_sidebar)
        brand_row.addWidget(self._collapse_btn)

        sb_layout.addLayout(brand_row)

        for key, label, icon_name in PRIMARY_NAV_ITEMS:
            btn = self._make_nav_button(key, label, icon_name)
            sb_layout.addWidget(btn)

        sb_layout.addStretch(1)

        divider = QFrame()
        divider.setObjectName("SidebarDivider")
        divider.setFrameShape(QFrame.Shape.HLine)
        sb_layout.addWidget(divider)
        sb_layout.addSpacing(4)

        for key, label, icon_name in SECONDARY_NAV_ITEMS:
            btn = self._make_nav_button(key, label, icon_name)
            sb_layout.addWidget(btn)

        root_layout.addWidget(self._sidebar)

        # --- Right Area (Top Bar + Content Stack) ---
        right_col = QWidget()
        right_col.setObjectName("AppContentArea")
        right_layout = QVBoxLayout(right_col)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(0)

        # Top Bar
        self._topbar = QFrame()
        self._topbar.setObjectName("TopBar")
        self._topbar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._topbar.setFixedHeight(60)
        tb_layout = QHBoxLayout(self._topbar)
        tb_layout.setContentsMargins(20, 10, 20, 10)
        tb_layout.setSpacing(12)

        # Search container
        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("Search people or albums...")
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.setMaximumWidth(360)
        self._search_edit.setMinimumWidth(200)
        self._search_edit.setToolTip("Search discovered people and albums")
        self._search_edit.textChanged.connect(self._on_search_text_changed)
        self._search_edit.returnPressed.connect(self._execute_search)
        tb_layout.addWidget(self._search_edit, stretch=1)

        tb_layout.addStretch(1)

        # Status indicator pill
        self._status_pill = QLabel("No folder selected")
        self._status_pill.setProperty("pill", "neutral")
        self._status_pill.setToolTip("Current library and scan status")
        tb_layout.addWidget(self._status_pill)

        # Primary Scan / Select Folder button in top bar
        self._topbar_scan_btn = QPushButton("Select Folder")
        self._topbar_scan_btn.setProperty("variant", "primary")
        self._topbar_scan_btn.setToolTip("Choose a photo folder or start scanning")
        self._topbar_scan_btn.clicked.connect(self._on_primary_scan_action)
        tb_layout.addWidget(self._topbar_scan_btn)

        right_layout.addWidget(self._topbar)

        # Stacked content pages (created lazily)
        self._stack = QStackedWidget()
        right_layout.addWidget(self._stack, stretch=1)

        root_layout.addWidget(right_col, stretch=1)

        # Toast banner (anchored over main window)
        self._toast = ToastBanner(self)

    def _make_nav_button(self, key: str, label: str, icon_name: str) -> QPushButton:
        btn = QPushButton(label)
        btn.setProperty("role", "nav")
        btn.setProperty("navKey", key)
        btn.setProperty("navLabel", label)
        btn.setProperty("iconName", icon_name)
        btn.setProperty("active", False)
        btn.setCheckable(False)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setMinimumHeight(38)
        btn.setToolTip(label)
        btn.clicked.connect(lambda _checked=False, k=key: self.navigate_to(k))
        self._nav_buttons[key] = btn
        return btn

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
        try:
            from autosorter.app.dashboard_page import DashboardPage

            page = DashboardPage(self)
            page.select_folder_requested.connect(self._pick_photo_folder)
            page.scan_requested.connect(self._on_primary_scan_action)
            page.cancel_requested.connect(self._cancel_pipeline)
            page.navigate_requested.connect(self.navigate_to)
            page.photo_activated.connect(self._open_photo_viewer)
            return page
        except ImportError:
            return _LazyPlaceholderPage(
                "home",
                "Dashboard",
                "Choose a photo folder to organize your library offline.",
                "Select Folder",
                self._pick_photo_folder,
            )

    def _build_photos_page(self) -> QWidget:
        return _LazyPlaceholderPage(
            "photos",
            "Photos",
            "Select and scan a photo folder to browse your library here.",
            "Go to Home",
            lambda: self.navigate_to("home"),
        )

    def _build_people_page(self) -> QWidget:
        return _LazyPlaceholderPage(
            "people",
            "People",
            "People discovered in your photos will appear here for naming and grouping.",
            "Go to Home",
            lambda: self.navigate_to("home"),
        )

    def _build_albums_page(self) -> QWidget:
        return _LazyPlaceholderPage(
            "albums",
            "Albums",
            "Smart albums and your custom photo collections appear here.",
            "Go to Home",
            lambda: self.navigate_to("home"),
        )

    def _build_similar_page(self) -> QWidget:
        return _LazyPlaceholderPage(
            "similar",
            "Similar Faces",
            "Find matching faces across your entire library once photos are scanned.",
            "Go to Home",
            lambda: self.navigate_to("home"),
        )

    def _build_favorites_page(self) -> QWidget:
        return _LazyPlaceholderPage(
            "favorites",
            "Favorites",
            "Heart any photo in your library to collect your favorites here.",
            "Browse Photos",
            lambda: self.navigate_to("photos"),
        )

    def _build_export_page(self) -> QWidget:
        return _LazyPlaceholderPage(
            "export",
            "Export",
            "Copy organized person folders and albums safely to any destination.",
            "Go to Home",
            lambda: self.navigate_to("home"),
        )

    def _build_settings_page(self) -> QWidget:
        return _LazyPlaceholderPage(
            "settings",
            "Settings",
            "Configure appearance, scan speed, and folder locations.",
        )

    def _get_or_create_page(self, key: str) -> QWidget:
        if key in self._pages:
            return self._pages[key]
        builder = self._page_builders[key]
        page = builder()
        self._pages[key] = page
        self._stack.addWidget(page)
        return page

    def navigate_to(self, key: str) -> None:
        """Switch to a sidebar page, lazily creating it if needed."""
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

        for btn_key, btn in self._nav_buttons.items():
            is_active = btn_key == key
            btn.setProperty("active", is_active)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self._refresh_nav_icons(self._theme_manager.tokens)

        if hasattr(page, "refresh"):
            try:
                page.refresh()
            except Exception:
                log.exception("Failed to refresh page '%s'", key)

    # ==================================================================
    # Sidebar Collapse & Theming
    # ==================================================================

    def _toggle_sidebar(self) -> None:
        self._sidebar_collapsed = not self._sidebar_collapsed
        self._settings.setValue("ui/sidebar_collapsed", self._sidebar_collapsed)
        self._apply_sidebar_state()

    def _apply_sidebar_state(self) -> None:
        collapsed = self._sidebar_collapsed
        self._sidebar.setFixedWidth(
            SIDEBAR_COLLAPSED_WIDTH if collapsed else SIDEBAR_EXPANDED_WIDTH
        )
        self._brand_label.setVisible(not collapsed)
        self._collapse_btn.setToolTip(
            "Expand sidebar" if collapsed else "Collapse sidebar"
        )
        for btn in self._nav_buttons.values():
            label = btn.property("navLabel") or ""
            btn.setText("" if collapsed else label)

    def _on_theme_changed(self, tokens: ThemeTokens) -> None:
        apply_windows_backdrop(self, tokens.is_dark)
        self._brand_icon.setPixmap(get_icon_pixmap("sparkles", 20, tokens.accent))
        self._collapse_btn.setIcon(get_icon("sidebar", 16, tokens.icon_muted))
        self._refresh_nav_icons(tokens)
        self._refresh_scan_button_icon(tokens)

    def _refresh_nav_icons(self, tokens: ThemeTokens) -> None:
        for key, btn in self._nav_buttons.items():
            icon_name = btn.property("iconName") or key
            is_active = bool(btn.property("active"))
            color = tokens.accent if is_active else tokens.icon_muted
            btn.setIcon(get_icon(icon_name, 18, color))

    def _refresh_scan_button_icon(self, tokens: ThemeTokens) -> None:
        if self._pipeline_running:
            self._topbar_scan_btn.setIcon(get_icon("stop", 15, tokens.text_on_accent))
        elif self._photo_folder is None:
            self._topbar_scan_btn.setIcon(get_icon("folder", 15, tokens.text_on_accent))
        else:
            self._topbar_scan_btn.setIcon(get_icon("play", 15, tokens.text_on_accent))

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
            self.show_toast("Select a photo folder first to search.", kind="info")
            return

        db_path = self._data_folder / "library.db"
        matches_people: List[Any] = []
        if db_path.is_file():
            try:
                with Database(db_path) as db:
                    for p in db.get_all_persons():
                        if self._collections.is_person_hidden(p["id"]):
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
            empty_act = menu.addAction(f"No people or albums matching \"{query}\"")
            empty_act.setEnabled(False)
        else:
            if matches_people:
                hdr = menu.addAction("People")
                hdr.setEnabled(False)
                for p in matches_people[:8]:
                    act = QAction(
                        f"{p['display_name']} ({p['face_count']} photos)", menu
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

    def _jump_to_person(self, _person_id: int) -> None:
        self.navigate_to("people")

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
            QSettings("AutoSorter", "Auto-Sorter").value("pipeline/speed_mode", "normal")
        ).lower()
        for mode in SpeedMode:
            if mode.value == val:
                return mode
        return SpeedMode.NORMAL

    def _pick_photo_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select your photo folder")
        if not folder:
            return
        self.set_photo_folder(Path(folder))

    def set_photo_folder(self, folder: Path) -> None:
        """Set active photo folder, update auto data folder, and reload library state."""
        self._photo_folder = folder
        if not self._custom_data_folder:
            self._data_folder = self._photo_folder / ".autosorter"

        if self._data_folder is not None:
            setup_logging(self._data_folder)
            self._collections.set_data_folder(self._data_folder)

        self._reset_views()
        self._update_library_summary()

    def _pick_data_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select data storage folder")
        if not folder:
            return
        self._custom_data_folder = True
        self._data_folder = Path(folder)
        setup_logging(self._data_folder)
        self._collections.set_data_folder(self._data_folder)
        self._reset_views()
        self._update_library_summary()

    def _reset_views(self) -> None:
        """Clear cached viewers and notify instantiated pages of folder switch."""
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
        """Inspect library.db and update status pill, scan button, and active pages."""
        if self._data_folder is None:
            self._library_state = {}
            self._set_status_pill("No folder selected", "neutral")
            self._set_scan_button_text("Select Folder")
            self._refresh_current_page()
            return

        db_path = self._data_folder / "library.db"
        if not db_path.is_file():
            self._library_state = {}
            self._set_status_pill("Ready to scan", "neutral")
            self._set_scan_button_text("Start scan")
            self._refresh_current_page()
            return

        try:
            with Database(db_path) as db:
                state = db.get_pipeline_state()
            self._library_state = state
        except Exception:
            log.exception("Failed to read library state")
            self._library_state = {}
            self._set_status_pill("Ready to scan", "neutral")
            self._set_scan_button_text("Start scan")
            self._refresh_current_page()
            return

        has_work = (
            state.get("pending", 0) > 0
            or state.get("needs_detection", 0) > 0
            or state.get("unassigned", 0) > 0
        )
        if state.get("total", 0) == 0:
            self._set_scan_button_text("Start scan")
            self._set_status_pill("Ready to scan", "neutral")
        elif has_work:
            self._set_scan_button_text("Resume")
            self._set_status_pill("Paused · Resume ready", "warning")
        else:
            self._set_scan_button_text("Re-scan")
            self._set_status_pill(f"{state['total']} photos", "success")

        self._refresh_current_page()

    def _refresh_current_page(self) -> None:
        page = self._pages.get(self._current_page_key)
        if page is not None and hasattr(page, "refresh"):
            try:
                page.refresh()
            except Exception:
                log.exception("Failed refreshing current page")

    def _set_status_pill(self, text: str, variant: str = "neutral") -> None:
        self._status_pill.setText(text)
        self._status_pill.setProperty("pill", variant)
        self._status_pill.style().unpolish(self._status_pill)
        self._status_pill.style().polish(self._status_pill)

    def _set_scan_button_text(self, text: str) -> None:
        self._topbar_scan_btn.setText(text)
        self._refresh_scan_button_icon(self._theme_manager.tokens)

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

        setup_logging(self._data_folder)
        self._pipeline_worker = PipelineWorker(
            self._photo_folder,
            self._data_folder,
            speed_mode=self._speed_mode,
        )
        self._pipeline_worker.stage_changed.connect(self._on_stage_changed)
        self._pipeline_worker.progress.connect(self._on_pipeline_progress)
        self._pipeline_worker.pipeline_finished.connect(self._on_pipeline_finished)
        self._pipeline_worker.error.connect(self._on_pipeline_error)

        self._pipeline_running = True
        self._current_stage_num = 1
        self._stage_start_time = time.monotonic()

        self._set_scan_button_text("Cancel")
        self._set_status_pill("Scanning...", "accent")

        home = self._pages.get("home")
        if home is not None and hasattr(home, "set_scanning_state"):
            home.set_scanning_state(True)
            home.update_scan_progress(1, _STAGE_TITLES[1], 0, 0, "Preparing...")

        self._pipeline_worker.start(QThread.Priority.LowPriority)

    def _cancel_pipeline(self) -> None:
        if self._pipeline_worker is not None:
            self._pipeline_worker.cancel()
        self._topbar_scan_btn.setEnabled(False)
        self._topbar_scan_btn.setText("Cancelling...")
        self._set_status_pill("Stopping...", "warning")

    def _on_stage_changed(
        self, _stage_name: str, stage_num: int, _total_stages: int
    ) -> None:
        self._current_stage_num = stage_num
        self._stage_start_time = time.monotonic()
        title = _STAGE_TITLES.get(stage_num, "Processing")
        self._set_status_pill(f"Stage {stage_num}/4: {title}", "accent")

        home = self._pages.get("home")
        if home is not None and hasattr(home, "update_scan_progress"):
            home.update_scan_progress(stage_num, title, 0, 0, "Starting stage...")

    def _on_pipeline_progress(self, done: int, total: int, detail: str) -> None:
        title = _STAGE_TITLES.get(self._current_stage_num, "Processing")
        eta_text = self._format_eta(done, total)
        info_text = f"{detail} · {eta_text}" if eta_text else detail

        home = self._pages.get("home")
        if home is not None and hasattr(home, "update_scan_progress"):
            home.update_scan_progress(
                self._current_stage_num, title, done, total, info_text
            )

    def _format_eta(self, done: int, total: int) -> str:
        if total <= 0 or done < 3:
            return "Estimating time..."
        elapsed = time.monotonic() - self._stage_start_time
        if elapsed < 0.8:
            return "Estimating time..."
        remaining = max(0.0, (elapsed / done) * (total - done))
        secs = int(round(remaining))
        if secs < 60:
            return f"~{secs}s left"
        mins, rem = divmod(secs, 60)
        return f"~{mins}m {rem}s left"

    def _on_pipeline_finished(self, summary: dict) -> None:
        self._pipeline_running = False
        self._pipeline_worker = None
        self._topbar_scan_btn.setEnabled(True)

        home = self._pages.get("home")
        if home is not None and hasattr(home, "set_scanning_state"):
            home.set_scanning_state(False)

        self._update_library_summary()

        if summary.get("cancelled"):
            self.show_toast(
                "Scan paused. You can resume anytime right where you left off.",
                kind="warning",
            )
        else:
            new_cnt = summary.get("files_new", 0)
            people_cnt = summary.get("persons_found", 0)
            if new_cnt or people_cnt:
                self.show_toast(
                    f"Scan complete: {new_cnt} new photos, {people_cnt} people grouped.",
                    kind="success",
                )
            else:
                self.show_toast("Library is up to date.", kind="success")

    def _on_pipeline_error(self, message: str) -> None:
        self._pipeline_running = False
        self._pipeline_worker = None
        self._topbar_scan_btn.setEnabled(True)
        self._set_scan_button_text("Resume")
        self._set_status_pill("Error", "warning")

        home = self._pages.get("home")
        if home is not None and hasattr(home, "set_scanning_state"):
            home.set_scanning_state(False)

        self.show_toast(f"Scan paused due to an error: {message}", kind="error")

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
        with Database(db_path) as db:
            faces = db.get_faces_for_image(image_row["id"])

        from autosorter.app.photo_viewer import PhotoViewer

        viewer = PhotoViewer(image_row["path"], faces, data_folder=self._data_folder)
        viewer.changed.connect(self._refresh_current_page)
        viewer.show()
        self._viewers.append(viewer)

    def show_toast(
        self,
        message: str,
        kind: str = "info",
        duration_ms: int = 4000,
        undo_callback: Optional[Callable[[], None]] = None,
    ) -> None:
        self._toast.show_message(
            message, kind=kind, duration_ms=duration_ms, undo_callback=undo_callback
        )

    # ==================================================================
    # Geometry & Lifecycle
    # ==================================================================

    def _restore_geometry(self) -> None:
        geom = self._settings.value("ui/geometry")
        if isinstance(geom, QByteArray) and not geom.isEmpty():
            self.restoreGeometry(geom)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "_toast") and self._toast.isVisible():
            self._toast.reposition()

    def closeEvent(self, event) -> None:
        self._settings.setValue("ui/geometry", self.saveGeometry())
        for viewer in list(self._viewers):
            try:
                viewer.close()
            except Exception:
                pass
        self._viewers.clear()
        super().closeEvent(event)
