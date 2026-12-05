"""
Home Dashboard page for Auto-Sorter.

Includes:
1. Hero card (first-run privacy onboarding vs post-setup folder & Scan/Resume/Cancel)
2. Scan progress card (visible only while scanning: 4-stage stepper, progress bar, count+%, ETA, Cancel)
3. Compact clickable Stat cards (Photos, People, Albums, Favorites)
4. Quick actions row (Review new people, Find similar photos, Create album, Export)
5. Horizontally scrolling People strip (top ~10 circular avatars + View all)
6. Recently added thumbnail strip (max ~12 cached thumbnails + View all)
7. Friendly empty states when sections have no data yet
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPixmap, QPixmapCache
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from autosorter.app.icons import get_icon, get_icon_pixmap
from autosorter.app.theme import ThemeTokens, get_theme_manager
from autosorter.app.widgets import (
    AvatarLabel,
    EmptyStateWidget,
    GlassCard,
    StageStepper,
    StatCard,
)
from autosorter.core.db import Database

if TYPE_CHECKING:
    from autosorter.app.main_window import MainWindow

log = logging.getLogger(__name__)

_PEOPLE_STRIP_LIMIT = 10
_RECENT_STRIP_LIMIT = 12
_RECENT_THUMB_SIZE = 92


class _PersonStripChip(QFrame):
    """Compact clickable circular-avatar person chip for the Dashboard strip."""

    clicked = Signal(int)

    def __init__(
        self,
        person_id: int,
        name: str,
        count: int,
        thumb_path: Optional[str],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._person_id = person_id
        self.setProperty("card", "interactive")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedSize(108, 128)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 10, 8, 8)
        layout.setSpacing(4)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        avatar = AvatarLabel(56)
        avatar.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        avatar.set_image_path(thumb_path)
        layout.addWidget(avatar, alignment=Qt.AlignmentFlag.AlignCenter)

        name_lbl = QLabel(name)
        name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        name_lbl.setStyleSheet("font-size: 12px; font-weight: 600;")
        name_lbl.setWordWrap(False)
        name_lbl.setToolTip(name)
        name_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(name_lbl)

        count_lbl = QLabel(f"{count} photo{'s' if count != 1 else ''}")
        count_lbl.setProperty("role", "caption")
        count_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        count_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(count_lbl)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit(self._person_id)
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit(self._person_id)
            return
        super().keyPressEvent(event)


class _RecentThumbTile(QFrame):
    """Small rounded thumbnail tile for the Dashboard Recently Added strip."""

    clicked = Signal()

    def __init__(
        self,
        thumb_path: Optional[str],
        tooltip: str,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setProperty("card", "interactive")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedSize(_RECENT_THUMB_SIZE + 8, _RECENT_THUMB_SIZE + 8)
        self.setToolTip(tooltip)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._img_lbl = QLabel()
        self._img_lbl.setFixedSize(_RECENT_THUMB_SIZE, _RECENT_THUMB_SIZE)
        self._img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(self._img_lbl)

        self._load_thumb(thumb_path)

    def _load_thumb(self, thumb_path: Optional[str]) -> None:
        if thumb_path and Path(thumb_path).is_file():
            cache_key = f"recent:{_RECENT_THUMB_SIZE}:{thumb_path}"
            pm = QPixmapCache.find(cache_key)
            if pm is None or pm.isNull():
                raw = QPixmap(thumb_path)
                if not raw.isNull():
                    pm = self._rounded_crop(raw, _RECENT_THUMB_SIZE, 8)
                    QPixmapCache.insert(cache_key, pm)
            if pm is not None and not pm.isNull():
                self._img_lbl.setPixmap(pm)
                return

        t = get_theme_manager().tokens
        self._img_lbl.setPixmap(get_icon_pixmap("photos", 24, t.icon_muted))

    @staticmethod
    def _rounded_crop(src: QPixmap, size: int, radius: int) -> QPixmap:
        scaled = src.scaled(
            size,
            size,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        cx = max(0, (scaled.width() - size) // 2)
        cy = max(0, (scaled.height() - size) // 2)
        cropped = scaled.copy(cx, cy, size, size)

        out = QPixmap(size, size)
        out.fill(Qt.GlobalColor.transparent)
        painter = QPainter(out)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        path = QPainterPath()
        path.addRoundedRect(0, 0, size, size, radius, radius)
        painter.setClipPath(path)
        painter.drawPixmap(0, 0, cropped)
        painter.end()
        return out

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            return
        super().keyPressEvent(event)


class DashboardPage(QWidget):
    """Home Dashboard page with hero card, progress card, stats, quick actions, and strips."""

    select_folder_requested = Signal()
    scan_requested = Signal()
    cancel_requested = Signal()
    navigate_requested = Signal(str)
    photo_activated = Signal(object, object)  # (image_row, image_list)

    def __init__(self, main_window: "MainWindow", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._mw = main_window
        self._is_scanning = False
        self._recent_rows: List[Any] = []

        self._build_ui()
        tm = get_theme_manager()
        tm.theme_changed.connect(self._on_theme_changed)
        self._on_theme_changed(tm.tokens)
        self.refresh()

    # ==================================================================
    # UI Construction
    # ==================================================================

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        body = QWidget()
        self._body_layout = QVBoxLayout(body)
        self._body_layout.setContentsMargins(24, 16, 24, 20)
        self._body_layout.setSpacing(12)
        scroll.setWidget(body)

        # Page Header
        header_row = QHBoxLayout()
        page_title = QLabel("Home")
        page_title.setProperty("role", "pageTitle")
        header_row.addWidget(page_title)
        header_row.addStretch(1)

        privacy_badge = QLabel("Offline & Private")
        privacy_badge.setProperty("pill", "neutral")
        privacy_badge.setToolTip("All photo scanning and face recognition runs locally on your PC")
        header_row.addWidget(privacy_badge)
        self._body_layout.addLayout(header_row)

        # 1. Hero Card
        self._build_hero_card()

        # 2. Scan Progress Card (hidden when idle)
        self._build_progress_card()

        # 3. Stat Cards Row
        stats_row = QHBoxLayout()
        stats_row.setSpacing(12)
        self._stat_photos = StatCard("photos", "Photos", "0")
        self._stat_photos.clicked.connect(lambda: self.navigate_requested.emit("photos"))
        stats_row.addWidget(self._stat_photos, stretch=1)

        self._stat_people = StatCard("people", "People", "0")
        self._stat_people.clicked.connect(lambda: self.navigate_requested.emit("people"))
        stats_row.addWidget(self._stat_people, stretch=1)

        self._stat_albums = StatCard("albums", "Albums", "0")
        self._stat_albums.clicked.connect(lambda: self.navigate_requested.emit("albums"))
        stats_row.addWidget(self._stat_albums, stretch=1)

        self._stat_favorites = StatCard("favorites", "Favorites", "0")
        self._stat_favorites.clicked.connect(lambda: self.navigate_requested.emit("favorites"))
        stats_row.addWidget(self._stat_favorites, stretch=1)
        self._body_layout.addLayout(stats_row)

        # 4. Quick Actions Row
        qa_card = GlassCard("glass")
        qa_outer = QHBoxLayout(qa_card)
        qa_outer.setContentsMargins(16, 10, 16, 10)
        qa_outer.setSpacing(10)

        qa_label = QLabel("Quick actions")
        qa_label.setProperty("role", "sectionTitle")
        qa_outer.addWidget(qa_label)
        qa_outer.addSpacing(4)

        self._qa_review_btn = QPushButton("Review people")
        self._qa_review_btn.setToolTip("Review and organize discovered people")
        self._qa_review_btn.clicked.connect(lambda: self.navigate_requested.emit("people"))
        qa_outer.addWidget(self._qa_review_btn)

        self._qa_similar_btn = QPushButton("Find similar")
        self._qa_similar_btn.setToolTip("Find matching faces across your library")
        self._qa_similar_btn.clicked.connect(lambda: self.navigate_requested.emit("similar"))
        qa_outer.addWidget(self._qa_similar_btn)

        self._qa_album_btn = QPushButton("Create album")
        self._qa_album_btn.setToolTip("Create a custom album or browse smart albums")
        self._qa_album_btn.clicked.connect(lambda: self.navigate_requested.emit("albums"))
        qa_outer.addWidget(self._qa_album_btn)

        self._qa_export_btn = QPushButton("Export")
        self._qa_export_btn.setToolTip("Export organized folders to disk")
        self._qa_export_btn.clicked.connect(lambda: self.navigate_requested.emit("export"))
        qa_outer.addWidget(self._qa_export_btn)

        qa_outer.addStretch(1)
        self._body_layout.addWidget(qa_card)

        # 5. People Strip
        self._build_people_strip()

        # 6. Recently Added Strip
        self._build_recent_strip()

        self._body_layout.addStretch(1)

    def _build_hero_card(self) -> None:
        self._hero_card = GlassCard("hero")
        hero_layout = QHBoxLayout(self._hero_card)
        hero_layout.setContentsMargins(20, 16, 20, 16)
        hero_layout.setSpacing(16)

        self._hero_icon_box = QLabel()
        self._hero_icon_box.setFixedSize(52, 52)
        self._hero_icon_box.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hero_layout.addWidget(self._hero_icon_box, alignment=Qt.AlignmentFlag.AlignVCenter)

        text_col = QVBoxLayout()
        text_col.setSpacing(4)

        self._hero_title = QLabel("Choose a photo folder to get started")
        self._hero_title.setProperty("role", "pageTitle")
        self._hero_title.setWordWrap(True)
        self._hero_title.setMinimumWidth(0)
        text_col.addWidget(self._hero_title)

        self._hero_subtitle = QLabel(
            "Everything stays 100% offline and private on your computer — your photos are never uploaded or altered."
        )
        self._hero_subtitle.setProperty("role", "secondary")
        self._hero_subtitle.setWordWrap(True)
        self._hero_subtitle.setMinimumWidth(0)
        text_col.addWidget(self._hero_subtitle)

        self._hero_path_label = QLabel("")
        self._hero_path_label.setProperty("role", "caption")
        self._hero_path_label.setWordWrap(True)
        self._hero_path_label.setMinimumWidth(0)
        self._hero_path_label.setVisible(False)
        text_col.addWidget(self._hero_path_label)

        hero_layout.addLayout(text_col, stretch=1)

        btn_col = QHBoxLayout()
        btn_col.setSpacing(8)

        self._hero_change_btn = QPushButton("Change folder")
        self._hero_change_btn.setToolTip("Choose a different photo folder")
        self._hero_change_btn.clicked.connect(self.select_folder_requested.emit)
        self._hero_change_btn.setVisible(False)
        btn_col.addWidget(self._hero_change_btn)

        self._hero_primary_btn = QPushButton("Select Folder")
        self._hero_primary_btn.setProperty("variant", "primary")
        self._hero_primary_btn.setMinimumHeight(40)
        self._hero_primary_btn.clicked.connect(self._on_hero_primary_clicked)
        btn_col.addWidget(self._hero_primary_btn)

        hero_layout.addLayout(btn_col)
        self._body_layout.addWidget(self._hero_card)

    def _build_progress_card(self) -> None:
        self._progress_card = GlassCard("glass")
        self._progress_card.setVisible(False)
        p_layout = QVBoxLayout(self._progress_card)
        p_layout.setContentsMargins(20, 16, 20, 16)
        p_layout.setSpacing(10)

        top_row = QHBoxLayout()
        self._stage_title_lbl = QLabel("Stage 1/4: Scanning photos")
        self._stage_title_lbl.setProperty("role", "sectionTitle")
        top_row.addWidget(self._stage_title_lbl)
        top_row.addStretch(1)

        self._progress_stats_lbl = QLabel("0 / 0 · 0%")
        self._progress_stats_lbl.setProperty("role", "caption")
        top_row.addWidget(self._progress_stats_lbl)

        self._progress_cancel_btn = QPushButton("Cancel")
        self._progress_cancel_btn.setProperty("variant", "danger")
        self._progress_cancel_btn.clicked.connect(self.cancel_requested.emit)
        top_row.addWidget(self._progress_cancel_btn)
        p_layout.addLayout(top_row)

        self._stepper = StageStepper()
        p_layout.addWidget(self._stepper)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 0)
        p_layout.addWidget(self._progress_bar)

        self._progress_detail_lbl = QLabel("Preparing...")
        self._progress_detail_lbl.setProperty("role", "caption")
        p_layout.addWidget(self._progress_detail_lbl)

        self._body_layout.addWidget(self._progress_card)

    def _build_people_strip(self) -> None:
        section = GlassCard("glass")
        s_layout = QVBoxLayout(section)
        s_layout.setContentsMargins(16, 14, 16, 14)
        s_layout.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel("People")
        title.setProperty("role", "sectionTitle")
        hdr.addWidget(title)
        hdr.addStretch(1)

        self._people_view_all_btn = QPushButton("View all")
        self._people_view_all_btn.setProperty("variant", "ghost")
        self._people_view_all_btn.clicked.connect(lambda: self.navigate_requested.emit("people"))
        hdr.addWidget(self._people_view_all_btn)
        s_layout.addLayout(hdr)

        self._people_scroll = QScrollArea()
        self._people_scroll.setWidgetResizable(True)
        self._people_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._people_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._people_scroll.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._people_scroll.setMinimumWidth(0)
        self._people_scroll.setFixedHeight(144)

        self._people_row_host = QWidget()
        self._people_row = QHBoxLayout(self._people_row_host)
        self._people_row.setContentsMargins(2, 2, 2, 2)
        self._people_row.setSpacing(10)
        self._people_row.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._people_scroll.setWidget(self._people_row_host)
        s_layout.addWidget(self._people_scroll)

        self._people_empty = EmptyStateWidget(
            "people",
            "No people grouped yet",
            "Scan a photo folder to automatically detect faces and group them into people.",
        )
        self._people_empty.setVisible(False)
        s_layout.addWidget(self._people_empty)

        self._body_layout.addWidget(section)

    def _build_recent_strip(self) -> None:
        section = GlassCard("glass")
        s_layout = QVBoxLayout(section)
        s_layout.setContentsMargins(16, 14, 16, 14)
        s_layout.setSpacing(10)

        hdr = QHBoxLayout()
        title = QLabel("Recently added")
        title.setProperty("role", "sectionTitle")
        hdr.addWidget(title)
        hdr.addStretch(1)

        self._recent_view_all_btn = QPushButton("View all")
        self._recent_view_all_btn.setProperty("variant", "ghost")
        self._recent_view_all_btn.clicked.connect(lambda: self.navigate_requested.emit("photos"))
        hdr.addWidget(self._recent_view_all_btn)
        s_layout.addLayout(hdr)

        self._recent_scroll = QScrollArea()
        self._recent_scroll.setWidgetResizable(True)
        self._recent_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._recent_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._recent_scroll.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._recent_scroll.setMinimumWidth(0)
        self._recent_scroll.setFixedHeight(_RECENT_THUMB_SIZE + 22)

        self._recent_row_host = QWidget()
        self._recent_row = QHBoxLayout(self._recent_row_host)
        self._recent_row.setContentsMargins(2, 2, 2, 2)
        self._recent_row.setSpacing(10)
        self._recent_row.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._recent_scroll.setWidget(self._recent_row_host)
        s_layout.addWidget(self._recent_scroll)

        self._recent_empty = EmptyStateWidget(
            "photos",
            "No photos scanned yet",
            "Select a folder and start a scan to see your newest photos right here.",
        )
        self._recent_empty.setVisible(False)
        s_layout.addWidget(self._recent_empty)

        self._body_layout.addWidget(section)

    # ==================================================================
    # Data Refresh & State Updates
    # ==================================================================

    def _on_hero_primary_clicked(self) -> None:
        if self._is_scanning:
            self.cancel_requested.emit()
        elif self._mw.photo_folder is None:
            self.select_folder_requested.emit()
        else:
            self.scan_requested.emit()

    def set_scanning_state(self, scanning: bool) -> None:
        self._is_scanning = scanning
        self._progress_card.setVisible(scanning)
        self._hero_change_btn.setEnabled(not scanning)
        self._update_hero()

    def update_scan_progress(
        self, stage_num: int, stage_title: str, done: int, total: int, detail: str
    ) -> None:
        self._stage_title_lbl.setText(f"Stage {stage_num}/4: {stage_title}")
        self._stepper.set_stage(stage_num)

        if total > 0:
            self._progress_bar.setRange(0, total)
            self._progress_bar.setValue(done)
            pct = int(round((done / total) * 100))
            self._progress_stats_lbl.setText(f"{done:,} / {total:,} · {pct}%")
        else:
            self._progress_bar.setRange(0, 0)
            self._progress_stats_lbl.setText("Working...")

        self._progress_detail_lbl.setText(detail)

    def on_folder_changed(self) -> None:
        self._clear_layout_widgets(self._people_row)
        self._clear_layout_widgets(self._recent_row)
        self._recent_rows = []
        self.refresh()

    def on_hide(self) -> None:
        """Release strip widgets when navigating away so RAM stays minimal."""
        self._clear_layout_widgets(self._recent_row)
        self._recent_rows = []

    def refresh(self) -> None:
        self._update_hero()
        self._refresh_stats_and_strips()

    def _update_hero(self) -> None:
        photo_folder = self._mw.photo_folder
        state = self._mw.library_state

        if photo_folder is None:
            self._hero_title.setText("Choose a photo folder to get started")
            self._hero_subtitle.setText(
                "Everything stays 100% offline and private on your computer — your photos are never uploaded or altered."
            )
            self._hero_path_label.setVisible(False)
            self._hero_change_btn.setVisible(False)
            self._hero_primary_btn.setText("Select Folder")
            self._hero_primary_btn.setProperty("variant", "primary")
            self._refresh_btn_style(self._hero_primary_btn)
            return

        self._hero_path_label.setText(f"Folder: {photo_folder}")
        self._hero_path_label.setVisible(True)
        self._hero_change_btn.setVisible(True)

        total = state.get("total", 0)
        faces = state.get("faces", 0)
        persons = state.get("persons", 0)

        if total > 0:
            self._hero_title.setText(
                f"Library: {total:,} photos · {faces:,} faces · {persons:,} people"
            )
        else:
            self._hero_title.setText("Folder ready to scan")

        has_work = (
            state.get("pending", 0) > 0
            or state.get("needs_detection", 0) > 0
            or state.get("unassigned", 0) > 0
        )

        if self._is_scanning:
            self._hero_subtitle.setText("Scan is running in the background — your library stays safe.")
            self._hero_primary_btn.setText("Cancel")
            self._hero_primary_btn.setProperty("variant", "danger")
        elif total == 0:
            self._hero_subtitle.setText(
                "Click Start scan to index your photos and group faces locally."
            )
            self._hero_primary_btn.setText("Start scan")
            self._hero_primary_btn.setProperty("variant", "primary")
        elif has_work:
            self._hero_subtitle.setText(
                "Previous scan was paused. Resume to pick up right where you left off."
            )
            self._hero_primary_btn.setText("Resume")
            self._hero_primary_btn.setProperty("variant", "primary")
        else:
            self._hero_subtitle.setText(
                "All scanned photos are organized. Re-scan anytime to pick up new photos."
            )
            self._hero_primary_btn.setText("Re-scan")
            self._hero_primary_btn.setProperty("variant", "primary")

        self._refresh_btn_style(self._hero_primary_btn)

    def _refresh_stats_and_strips(self) -> None:
        data_folder = self._mw.data_folder
        store = self._mw.collections_store
        state = self._mw.library_state

        if data_folder is None or not (data_folder / "library.db").is_file():
            self._stat_photos.set_value("0")
            self._stat_people.set_value("0")
            self._stat_albums.set_value("0")
            self._stat_favorites.set_value("0")
            self._populate_people_strip([])
            self._populate_recent_strip([])
            return

        db_path = data_folder / "library.db"
        try:
            with Database(db_path) as db:
                all_images = db.get_all_images_with_thumbs()
                all_persons = db.get_all_persons()
                visible_persons, _hidden = store.filter_visible_persons(all_persons)

                person_cards = []
                for p in visible_persons[:_PEOPLE_STRIP_LIMIT]:
                    thumb = None
                    if p["cover_face_id"]:
                        face = db.get_face_by_id(p["cover_face_id"])
                        if face:
                            thumb = face["thumb_path"]
                    person_cards.append((p["id"], p["display_name"], p["face_count"], thumb))

                # Smart albums present + custom albums
                smart_count = 0
                if db.get_group_photos():
                    smart_count += 1
                if db.get_unknown_faces():
                    smart_count += 1
                if db.get_text_and_docs():
                    smart_count += 1
                album_count = smart_count + len(store.list_albums())
                fav_count = store.favorite_count(all_images)

            self._stat_photos.set_value(f"{state.get('total', len(all_images)):,}")
            self._stat_people.set_value(f"{len(visible_persons):,}")
            self._stat_albums.set_value(f"{album_count:,}")
            self._stat_favorites.set_value(f"{fav_count:,}")

            self._populate_people_strip(person_cards)
            recent = list(reversed(all_images[-_RECENT_STRIP_LIMIT:]))
            self._populate_recent_strip(recent)
        except Exception:
            log.exception("Failed to refresh dashboard data")

    def _populate_people_strip(self, person_cards: list) -> None:
        self._clear_layout_widgets(self._people_row)
        has_people = len(person_cards) > 0
        self._people_scroll.setVisible(has_people)
        self._people_empty.setVisible(not has_people)
        if not has_people:
            return

        for pid, name, count, thumb in person_cards:
            chip = _PersonStripChip(pid, name, count, thumb)
            chip.clicked.connect(lambda _pid: self.navigate_requested.emit("people"))
            self._people_row.addWidget(chip)

    def _populate_recent_strip(self, recent_rows: List[Any]) -> None:
        self._clear_layout_widgets(self._recent_row)
        self._recent_rows = recent_rows
        has_photos = len(recent_rows) > 0
        self._recent_scroll.setVisible(has_photos)
        self._recent_empty.setVisible(not has_photos)
        if not has_photos:
            return

        for row in recent_rows:
            title = Path(row["path"]).name if row["path"] else "Photo"
            tile = _RecentThumbTile(row["thumb_path"], title)
            tile.clicked.connect(
                lambda r=row: self.photo_activated.emit(r, self._recent_rows)
            )
            self._recent_row.addWidget(tile)

    @staticmethod
    def _clear_layout_widgets(layout: QHBoxLayout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    @staticmethod
    def _refresh_btn_style(btn: QPushButton) -> None:
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def _on_theme_changed(self, t: ThemeTokens) -> None:
        self._hero_icon_box.setStyleSheet(
            f"background-color: {t.accent_soft}; "
            f"border: 1px solid {t.accent_border}; "
            "border-radius: 14px;"
        )
        self._hero_icon_box.setPixmap(get_icon_pixmap("shield", 24, t.accent))

        self._qa_review_btn.setIcon(get_icon("people", 15, t.icon_primary))
        self._qa_similar_btn.setIcon(get_icon("similar", 15, t.icon_primary))
        self._qa_album_btn.setIcon(get_icon("plus", 15, t.icon_primary))
        self._qa_export_btn.setIcon(get_icon("export", 15, t.icon_primary))
        self._hero_change_btn.setIcon(get_icon("folder", 15, t.icon_primary))
