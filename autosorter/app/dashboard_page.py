"""
Home Dashboard page for Auto-Sorter.

Calm, content-first layout inside a single scroll area (zero nested scrollbars):
1. First run (no folder): centered empty state ("Choose a folder to organize your photos locally.").
2. Slim status row (no card boxes): folder name (full path in tooltip) + Change link +
   single primary Scan/Resume/Re-scan button, with summary/paused line directly underneath.
   While scanning, expands inline into plain stage names, thin progress bar, count + ETA,
   and a text-style Cancel link while keeping summary counts live.
3. People section: title + "View all" link + borderless horizontal row of circular avatars
   aligned with the section title.
4. Recently added: title + "View all" link + virtualized photo grid capped at 24 photos
   (4 px gaps, 8 px radius) scrolling together with the sections above.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

from PySide6.QtCore import QModelIndex, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPixmap, QPixmapCache
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from autosorter.app.photo_grid import PhotoGridModel, PhotoGridView
from autosorter.app.theme import ThemeTokens, get_theme_manager
from autosorter.app.widgets import AvatarLabel, ElidedLabel, EmptyStateWidget
from autosorter.core.db import Database

if TYPE_CHECKING:
    from autosorter.app.main_window import MainWindow

log = logging.getLogger(__name__)

_HOME_GRID_THUMB = 156
_HOME_GRID_GAP = 4
_HOME_GRID_RADIUS = 8
_RECENT_CAP = 24
_STAGE_NAMES = ("Scanning", "Detecting", "Recognizing", "Grouping")


class _RoundedThumbDelegate(QStyledItemDelegate):
    """Paints edge-to-edge 8 px rounded thumbnails with 4 px gaps (zero child widgets)."""

    def __init__(self, thumb_size: int = _HOME_GRID_THUMB, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._ts = thumb_size
        self._gap = _HOME_GRID_GAP
        self._radius = _HOME_GRID_RADIUS

    def set_thumb_size(self, thumb_size: int) -> None:
        self._ts = thumb_size

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(self._ts + self._gap, self._ts + self._gap)

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        # Flush left/top inside cell; right/bottom inset by exact gap
        rect = QRect(
            option.rect.x(),
            option.rect.y(),
            max(1, option.rect.width() - self._gap),
            max(1, option.rect.height() - self._gap),
        )

        row = index.data(Qt.ItemDataRole.UserRole)
        thumb_path = row["thumb_path"] if row is not None else None
        pm = self._get_cover_pixmap(thumb_path, rect.size())

        path = QPainterPath()
        path.addRoundedRect(rect, self._radius, self._radius)
        painter.setClipPath(path)

        t = get_theme_manager().tokens
        if pm is not None and not pm.isNull():
            painter.drawPixmap(rect, pm)
        else:
            painter.fillRect(rect, QColor(t.bg_hover))

        if option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(rect, QColor(255, 255, 255, 22 if t.is_dark else 30))

        painter.setClipping(False)
        if option.state & QStyle.StateFlag.State_HasFocus:
            painter.setPen(QColor(t.accent))
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), self._radius, self._radius)

        painter.restore()

    def _get_cover_pixmap(self, thumb_path: Optional[str], target: QSize) -> Optional[QPixmap]:
        if not thumb_path:
            return None
        key = f"grid_cover:{target.width()}x{target.height()}:{thumb_path}"
        pm = QPixmapCache.find(key)
        if pm is not None and not pm.isNull():
            return pm

        raw = QPixmap(str(thumb_path))
        if raw.isNull():
            return None
        scaled = raw.scaled(
            target,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        cx = max(0, (scaled.width() - target.width()) // 2)
        cy = max(0, (scaled.height() - target.height()) // 2)
        cropped = scaled.copy(QRect(cx, cy, target.width(), target.height()))
        QPixmapCache.insert(key, cropped)
        return cropped


class _EmbeddedPhotoGrid(PhotoGridView):
    """Virtualized PhotoGridView embedded in Home's single scroll area (no nested scrollbars)."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent, thumb_size=_HOME_GRID_THUMB)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setContentsMargins(0, 0, 0, 0)
        self.setViewportMargins(0, 0, 0, 0)
        self.setStyleSheet("QListView { background: transparent; border: none; outline: none; }")
        self.setSpacing(0)
        self.setGridSize(QSize(_HOME_GRID_THUMB + _HOME_GRID_GAP, _HOME_GRID_THUMB + _HOME_GRID_GAP))
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._delegate = _RoundedThumbDelegate(_HOME_GRID_THUMB, self)
        self.setItemDelegate(self._delegate)
        self.setMouseTracking(True)
        self.setFixedHeight(0)

    def wheelEvent(self, event) -> None:
        event.ignore()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.model() is not None:
            self.sync_height(self.width())

    def sync_height(self, available_width: int) -> None:
        model = self.model()
        count = model.rowCount() if model is not None else 0
        if count <= 0 or available_width <= 0:
            self.setFixedHeight(0)
            return
        # Reserve 8 px for overlay scrollbar + strict QListView < viewport width check
        usable_w = max(160, available_width - 8)
        cols = max(2, usable_w // (_HOME_GRID_THUMB + _HOME_GRID_GAP))
        cell_w = max(110, usable_w // cols)
        thumb_w = cell_w - _HOME_GRID_GAP
        self._delegate.set_thumb_size(thumb_w)
        self.setIconSize(QSize(thumb_w, thumb_w))
        self.setGridSize(QSize(cell_w, cell_w))
        rows = math.ceil(count / cols)
        self.setFixedHeight(rows * cell_w)


class _PersonItem(QFrame):
    """Borderless circular avatar + name + count; first avatar aligns flush left with title."""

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
        self.setProperty("interactive", "subtle")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 4, 8, 6)
        layout.setSpacing(4)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        avatar = AvatarLabel(64)
        avatar.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        avatar.set_person(thumb_path, name)
        layout.addWidget(avatar, alignment=Qt.AlignmentFlag.AlignLeft)

        name_lbl = ElidedLabel(name, Qt.TextElideMode.ElideRight)
        name_lbl.setFixedWidth(64)
        name_lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        name_lbl.setStyleSheet("font-size: 13px; font-weight: 500;")
        name_lbl.setToolTip(name)
        name_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(name_lbl, alignment=Qt.AlignmentFlag.AlignLeft)

        count_lbl = QLabel(f"{count} photo{'s' if count != 1 else ''}")
        count_lbl.setFixedWidth(64)
        count_lbl.setProperty("role", "caption")
        count_lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        count_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(count_lbl, alignment=Qt.AlignmentFlag.AlignLeft)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit(self._person_id)
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit(self._person_id)
            return
        super().keyPressEvent(event)


class DashboardPage(QWidget):
    """Home page: single scroll area containing status row, People strip, and virtualized photo grid."""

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
        self._person_chips: List[_PersonItem] = []

        self._build_ui()
        get_theme_manager().theme_changed.connect(self._on_theme_changed)
        self.refresh()

    # ==================================================================
    # UI Construction
    # ==================================================================

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # First-run empty state (short copy, max width, no orphan words)
        self._first_run_empty = EmptyStateWidget(
            "Choose a folder to organize your photos locally.",
            "Choose photo folder",
        )
        self._first_run_empty.action_triggered.connect(self.select_folder_requested.emit)
        root.addWidget(self._first_run_empty, stretch=1)

        # Single outer scroll area for Home when a folder is selected
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        root.addWidget(self._scroll, stretch=1)

        self._body = QWidget()
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(24, 18, 24, 24)
        self._body_layout.setSpacing(18)
        self._scroll.setWidget(self._body)

        # 1. Slim Status Section (no card wrapper)
        self._build_status_section()

        self._status_divider = QFrame()
        self._status_divider.setObjectName("SectionDivider")
        self._status_divider.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._status_divider.setFrameShape(QFrame.Shape.NoFrame)
        self._status_divider.setFixedHeight(1)
        self._body_layout.addWidget(self._status_divider)

        # 2. People Section (borderless circular avatars)
        self._build_people_section()

        # 3. Recently Added Section (real virtualized photo grid capped at 24)
        self._build_recent_section()

        self._body_layout.addStretch(1)

    def _build_status_section(self) -> None:
        status_wrap = QWidget()
        s_layout = QVBoxLayout(status_wrap)
        s_layout.setContentsMargins(0, 0, 0, 0)
        s_layout.setSpacing(2)

        # Top line: folder name ... Change + primary action
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(8)

        self._folder_label = ElidedLabel("", Qt.TextElideMode.ElideRight)
        self._folder_label.setProperty("role", "sectionTitle")
        top_row.addWidget(self._folder_label, stretch=1)

        self._change_btn = QPushButton("Change")
        self._change_btn.setProperty("variant", "link")
        self._change_btn.setToolTip("Choose a different photo folder")
        self._change_btn.clicked.connect(self.select_folder_requested.emit)
        top_row.addWidget(self._change_btn)

        self._primary_btn = QPushButton("Scan")
        self._primary_btn.setProperty("variant", "primary")
        self._primary_btn.clicked.connect(self._on_primary_clicked)
        top_row.addWidget(self._primary_btn)

        s_layout.addLayout(top_row)

        # Summary / paused line (always secondary text color; stays live during scan)
        self._summary_label = QLabel("")
        self._summary_label.setProperty("role", "caption")
        self._summary_label.setWordWrap(True)
        s_layout.addWidget(self._summary_label)

        # Scanning expansion (visible ONLY while scanning)
        self._scan_area = QWidget()
        scan_layout = QVBoxLayout(self._scan_area)
        scan_layout.setContentsMargins(0, 8, 0, 0)
        scan_layout.setSpacing(6)

        scan_top = QHBoxLayout()
        scan_top.setContentsMargins(0, 0, 0, 0)
        scan_top.setSpacing(10)

        self._scan_detail_label = ElidedLabel("Scanning photos", Qt.TextElideMode.ElideRight)
        self._scan_detail_label.setProperty("role", "caption")
        scan_top.addWidget(self._scan_detail_label, stretch=1)

        self._stages_label = QLabel("")
        self._stages_label.setProperty("role", "caption")
        scan_top.addWidget(self._stages_label)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setProperty("variant", "link")
        self._cancel_btn.clicked.connect(self.cancel_requested.emit)
        scan_top.addWidget(self._cancel_btn)

        scan_layout.addLayout(scan_top)

        self._progress_bar = QProgressBar()
        self._progress_bar.setRange(0, 0)
        scan_layout.addWidget(self._progress_bar)

        self._scan_area.setVisible(False)
        s_layout.addWidget(self._scan_area)

        self._body_layout.addWidget(status_wrap)

    def _build_people_section(self) -> None:
        self._people_section = QWidget()
        p_layout = QVBoxLayout(self._people_section)
        p_layout.setContentsMargins(0, 0, 0, 0)
        p_layout.setSpacing(10)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        title = QLabel("People")
        title.setProperty("role", "sectionTitle")
        hdr.addWidget(title)
        hdr.addStretch(1)

        self._people_view_all = QPushButton("View all")
        self._people_view_all.setProperty("variant", "link")
        self._people_view_all.clicked.connect(lambda: self.navigate_requested.emit("people"))
        hdr.addWidget(self._people_view_all)
        p_layout.addLayout(hdr)

        self._people_row_widget = QWidget()
        self._people_row = QHBoxLayout(self._people_row_widget)
        self._people_row.setContentsMargins(0, 0, 0, 0)
        self._people_row.setSpacing(10)
        self._people_row.setAlignment(Qt.AlignmentFlag.AlignLeft)
        p_layout.addWidget(self._people_row_widget)

        self._people_empty_lbl = QLabel("No people grouped yet.")
        self._people_empty_lbl.setProperty("role", "caption")
        self._people_empty_lbl.setVisible(False)
        p_layout.addWidget(self._people_empty_lbl)

        self._body_layout.addWidget(self._people_section)

    def _build_recent_section(self) -> None:
        self._recent_section = QWidget()
        r_layout = QVBoxLayout(self._recent_section)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.setSpacing(10)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        title = QLabel("Recently added")
        title.setProperty("role", "sectionTitle")
        hdr.addWidget(title)
        hdr.addStretch(1)

        self._recent_view_all = QPushButton("View all")
        self._recent_view_all.setProperty("variant", "link")
        self._recent_view_all.clicked.connect(lambda: self.navigate_requested.emit("photos"))
        hdr.addWidget(self._recent_view_all)
        r_layout.addLayout(hdr)

        self._recent_grid = _EmbeddedPhotoGrid()
        self._recent_grid.photo_activated.connect(
            lambda row: self.photo_activated.emit(row, self._recent_rows)
        )
        r_layout.addWidget(self._recent_grid)

        self._recent_empty_lbl = QLabel("No photos scanned yet.")
        self._recent_empty_lbl.setProperty("role", "caption")
        self._recent_empty_lbl.setVisible(False)
        r_layout.addWidget(self._recent_empty_lbl)

        self._body_layout.addWidget(self._recent_section)

    # ==================================================================
    # State & Data Refresh
    # ==================================================================

    def _on_primary_clicked(self) -> None:
        if self._is_scanning:
            self.cancel_requested.emit()
        else:
            self.scan_requested.emit()

    def set_scanning_state(self, scanning: bool) -> None:
        self._is_scanning = scanning
        self._scan_area.setVisible(scanning)
        self._status_divider.setVisible(not scanning)
        self._primary_btn.setVisible(not scanning)
        self._change_btn.setVisible(not scanning)
        self._update_status_row()

    def update_live_summary(self) -> None:
        """Refresh the summary count line without rebuilding the full grid."""
        self._update_status_row()

    def update_scan_progress(
        self, stage_num: int, stage_title: str, done: int, total: int, eta_text: str
    ) -> None:
        t = get_theme_manager().tokens
        parts = []
        for idx, name in enumerate(_STAGE_NAMES, start=1):
            if idx == stage_num:
                parts.append(f'<span style="color:{t.text_primary};font-weight:600;">{name}</span>')
            else:
                parts.append(name)
        self._stages_label.setText(" · ".join(parts))

        if total > 0:
            self._progress_bar.setRange(0, total)
            self._progress_bar.setValue(done)
            msg = f"{stage_title} · {done:,} of {total:,}"
            if eta_text:
                msg = f"{msg} · {eta_text}"
        else:
            self._progress_bar.setRange(0, 0)
            msg = f"{stage_title}..."
        self._scan_detail_label.setText(msg)

    def on_folder_changed(self) -> None:
        self._clear_people_row()
        self._recent_grid.setModel(None)
        self._recent_rows = []
        self.refresh()

    def on_hide(self) -> None:
        self._recent_grid.setModel(None)
        self._recent_rows = []
        self._recent_grid.sync_height(0)

    def refresh(self) -> None:
        photo_folder = self._mw.photo_folder
        has_folder = photo_folder is not None
        self._first_run_empty.setVisible(not has_folder)
        self._scroll.setVisible(has_folder)

        if not has_folder:
            return

        self._update_status_row()
        self._load_people_and_recent()
        self._relayout_responsive()

    def _update_status_row(self) -> None:
        photo_folder = self._mw.photo_folder
        if photo_folder is None:
            return
        state = self._mw.library_state

        folder_name = photo_folder.name or str(photo_folder)
        self._folder_label.setText(folder_name)
        self._folder_label.setToolTip(str(photo_folder))

        total = state.get("total", 0)
        processed = state.get("processed", 0)
        faces = state.get("faces", 0)
        persons = state.get("persons", 0)

        has_work = (
            state.get("pending", 0) > 0
            or state.get("needs_detection", 0) > 0
            or state.get("unassigned", 0) > 0
        )

        if self._is_scanning:
            self._summary_label.setText(
                f"{total:,} photo{'s' if total != 1 else ''} · "
                f"{faces:,} face{'s' if faces != 1 else ''} · "
                f"{persons:,} {'person' if persons == 1 else 'people'}"
            )
            return

        if total == 0:
            self._summary_label.setText("Folder not scanned yet")
            self._primary_btn.setText("Scan")
        elif has_work:
            self._summary_label.setText(
                f"Paused - {processed:,} of {total:,} photos processed"
            )
            self._primary_btn.setText("Resume")
        else:
            self._summary_label.setText(
                f"{total:,} photo{'s' if total != 1 else ''} · "
                f"{faces:,} face{'s' if faces != 1 else ''} · "
                f"{persons:,} {'person' if persons == 1 else 'people'}"
            )
            self._primary_btn.setText("Re-scan")

    def _load_people_and_recent(self) -> None:
        data_folder = self._mw.data_folder
        store = self._mw.collections_store

        self._clear_people_row()

        if data_folder is None or not (data_folder / "library.db").is_file():
            self._people_row_widget.setVisible(False)
            self._people_empty_lbl.setVisible(True)
            self._people_view_all.setVisible(False)

            self._recent_grid.setModel(None)
            self._recent_grid.setVisible(False)
            self._recent_empty_lbl.setVisible(True)
            self._recent_view_all.setVisible(False)
            self._recent_rows = []
            return

        try:
            with Database(data_folder / "library.db") as db:
                all_images = db.get_all_images_with_thumbs()
                all_persons = db.get_all_persons()
                visible_persons, _hidden = store.filter_visible_persons(all_persons)

                for p in visible_persons[:16]:
                    thumb = None
                    if p["cover_face_id"]:
                        face = db.get_face_by_id(p["cover_face_id"])
                        if face:
                            thumb = face["thumb_path"]
                    chip = _PersonItem(p["id"], p["display_name"], p["face_count"], thumb)
                    chip.clicked.connect(lambda _pid: self.navigate_requested.emit("people"))
                    self._person_chips.append(chip)
                    self._people_row.addWidget(chip)

            has_people = len(self._person_chips) > 0
            self._people_row_widget.setVisible(has_people)
            self._people_empty_lbl.setVisible(not has_people)
            self._people_view_all.setVisible(has_people)

            # Cap Recently added at ~24 newest photos
            self._recent_rows = list(reversed(all_images[-_RECENT_CAP:]))
            has_photos = len(self._recent_rows) > 0
            self._recent_grid.setVisible(has_photos)
            self._recent_empty_lbl.setVisible(not has_photos)
            self._recent_view_all.setVisible(has_photos)
            if has_photos:
                self._recent_grid.setModel(PhotoGridModel(self._recent_rows, _HOME_GRID_THUMB))
            else:
                self._recent_grid.setModel(None)
        except Exception:
            log.exception("Failed loading Home dashboard data")

    def _clear_people_row(self) -> None:
        self._person_chips.clear()
        while self._people_row.count():
            item = self._people_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _relayout_responsive(self) -> None:
        avail_w = max(240, self._scroll.viewport().width() - 48)
        if self._person_chips:
            item_slot = 82  # 64 avatar + 8 right margin + 10 spacing
            max_visible = max(1, (avail_w + 10) // item_slot)
            for idx, chip in enumerate(self._person_chips):
                chip.setVisible(idx < max_visible)

        if self._recent_grid.isVisible():
            self._recent_grid.sync_height(avail_w)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._relayout_responsive()

    def _on_theme_changed(self, _tokens: ThemeTokens) -> None:
        if self._recent_grid.isVisible():
            self._recent_grid.viewport().update()
