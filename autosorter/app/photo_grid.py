"""
Virtualized photo grid using Qt Model/View + custom delegate.

Supports:
- 50,000+ photos with lazy thumbnail loading via QPixmapCache (never loads full images)
- 4 px gaps, 8 px rounded corners, responsive full-width stretching
- Hover favorite heart toggle & selection badge painted in delegate (zero child QLabels)
- Multi-select via ExtendedSelection or click-to-open in PhotoViewer
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Set

from PySide6.QtCore import QAbstractListModel, QModelIndex, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImageReader,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPixmapCache,
)
from PySide6.QtWidgets import QFrame, QListView, QStyle, QStyledItemDelegate, QStyleOptionViewItem, QWidget

from autosorter.app.icons import get_icon_pixmap
from autosorter.app.theme import get_theme_manager

# Cap thumbnail cache at 20 MB so full-library scrolling stays under low-end RAM limits
QPixmapCache.setCacheLimit(20 * 1024)

GRID_THUMB_SIZE = 156
GRID_GAP = 4
GRID_RADIUS = 8


class PhotoGridModel(QAbstractListModel):
    """Model backing the photo grid. Loads thumbnails lazily via QPixmapCache."""

    def __init__(self, rows: Sequence[Any], thumb_size: int = GRID_THUMB_SIZE) -> None:
        super().__init__()
        self._rows = list(rows)
        self._ts = thumb_size
        self.data_call_count = 0

    def rows(self) -> list:
        return self._rows

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        self.data_call_count += 1
        if not index.isValid():
            return None
        row = self._rows[index.row()]
        if role == Qt.ItemDataRole.DecorationRole:
            key = row["thumb_path"]
            if not key:
                return None
            key_str = str(key)
            pm = QPixmapCache.find(key_str)
            if pm is None or pm.isNull():
                pm = QPixmap(key_str)
                if pm.isNull():
                    return None
                pm = pm.scaled(
                    self._ts,
                    self._ts,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                QPixmapCache.insert(key_str, pm)
            return QIcon(pm)
        if role == Qt.ItemDataRole.UserRole:
            return row
        return None


class PhotoGridDelegate(QStyledItemDelegate):
    """Lightweight delegate painting rounded cover thumbs, hover heart, and selection state."""

    def __init__(self, view: "PhotoGridView") -> None:
        super().__init__(view)
        self._view = view
        self._ts = GRID_THUMB_SIZE
        self._cols = 6
        self._content_width = 0

    def set_grid_metrics(self, thumb_size: int, cols: int, content_width: int) -> None:
        self._ts = thumb_size
        self._cols = max(1, cols)
        self._content_width = content_width

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(self._ts + GRID_GAP, self._ts + GRID_GAP)

    @staticmethod
    def _heart_rect(tile_rect: QRect) -> QRect:
        return QRect(tile_rect.right() - 32, tile_rect.top() + 6, 26, 26)

    @staticmethod
    def _check_rect(tile_rect: QRect) -> QRect:
        return QRect(tile_rect.left() + 6, tile_rect.top() + 6, 22, 22)

    def tile_rect_for_option(self, option_rect: QRect, row_idx: int) -> QRect:
        col = row_idx % self._cols
        x = option_rect.x()
        y = option_rect.y()
        w = max(1, option_rect.width() - GRID_GAP)
        h = max(1, option_rect.height() - GRID_GAP)
        if col == self._cols - 1 and self._content_width > x:
            w = max(1, min(w + GRID_GAP + 6, self._content_width - x))
        return QRect(x, y, w, h)

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = self.tile_rect_for_option(option.rect, index.row())
        row = index.data(Qt.ItemDataRole.UserRole)
        thumb_path = row["thumb_path"] if row is not None else None
        row_id = row["id"] if row is not None and "id" in row.keys() else None
        is_fav = row_id in self._view.favorite_ids if row_id is not None else False
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
        is_hovered = (index.row() == self._view.hovered_row) or bool(
            option.state & QStyle.StateFlag.State_MouseOver
        )
        multi_active = self._view.selection_mode_active or len(
            self._view.selectionModel().selectedIndexes()
        ) > 0

        t = get_theme_manager().tokens
        pm = self._get_cover_pixmap(thumb_path, rect.size())

        path = QPainterPath()
        path.addRoundedRect(rect, GRID_RADIUS, GRID_RADIUS)
        painter.setClipPath(path)

        if pm is not None and not pm.isNull():
            painter.drawPixmap(rect, pm)
        else:
            painter.fillRect(rect, QColor(t.bg_hover))

        if is_hovered and not is_selected:
            painter.fillRect(rect, QColor(0, 0, 0, 35))
        if is_selected:
            painter.fillRect(rect, QColor(37, 99, 235, 55))

        painter.setClipping(False)

        # Selection border & top-left check badge
        if is_selected:
            pen = QPen(QColor(t.accent), 2)
            painter.setPen(pen)
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), GRID_RADIUS, GRID_RADIUS)

        if is_selected or (is_hovered and multi_active):
            c_rect = self._check_rect(rect)
            painter.setPen(
                QPen(QColor(t.accent if is_selected else "#ffffff"), 1.5)
            )
            painter.setBrush(
                QColor(t.accent) if is_selected else QColor(0, 0, 0, 120)
            )
            painter.drawEllipse(c_rect)
            if is_selected:
                check_pm = get_icon_pixmap("check", 13, "#ffffff")
                painter.drawPixmap(c_rect.adjusted(4, 4, -5, -5), check_pm)

        # Favorite heart overlay:
        # - On Favorites page: shown on hover only ("remove from favorites")
        # - On Photos/other pages: shown on hover or when favorited
        show_heart = is_hovered if self._view.favorites_page_mode else (is_hovered or is_fav)
        if show_heart:
            h_rect = self._heart_rect(rect)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 135 if is_hovered else 95))
            painter.drawEllipse(h_rect)
            icon_name = "favorites_filled" if is_fav else "favorites"
            heart_color = t.accent if is_fav else "#ffffff"
            heart_pm = get_icon_pixmap(icon_name, 14, heart_color)
            painter.drawPixmap(h_rect.adjusted(6, 6, -6, -6), heart_pm)

        if option.state & QStyle.StateFlag.State_HasFocus and not is_selected:
            painter.setPen(QPen(QColor(t.accent), 1))
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), GRID_RADIUS, GRID_RADIUS)

        painter.restore()

    def _get_cover_pixmap(self, thumb_path: Optional[str], target: QSize) -> Optional[QPixmap]:
        if not thumb_path:
            return None
        key = f"grid_cover:{target.width()}x{target.height()}:{thumb_path}"
        pm = QPixmapCache.find(key)
        if pm is not None and not pm.isNull():
            return pm

        reader = QImageReader(str(thumb_path))
        reader.setAutoTransform(True)
        src_sz = reader.size()
        if src_sz.isValid() and src_sz.width() > 0 and src_sz.height() > 0:
            scaled_sz = src_sz.scaled(
                target, Qt.AspectRatioMode.KeepAspectRatioByExpanding
            )
            reader.setScaledSize(scaled_sz)
            img = reader.read()
            if img.isNull():
                return None
            cx = max(0, (img.width() - target.width()) // 2)
            cy = max(0, (img.height() - target.height()) // 2)
            cropped = QPixmap.fromImage(
                img.copy(QRect(cx, cy, target.width(), target.height()))
            )
        else:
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


class PhotoGridView(QListView):
    """Virtualized photo grid with uniform rounded tiles, hover heart, and multi-select."""

    photo_activated = Signal(object)
    favorite_toggled = Signal(object)
    selection_changed = Signal(int)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        thumb_size: int = GRID_THUMB_SIZE,
        favorites_page_mode: bool = False,
    ) -> None:
        super().__init__(parent)
        self._ts = thumb_size
        self._cols = 5
        self.hovered_row: int = -1
        self.favorite_ids: Set[Any] = set()
        self.favorites_page_mode: bool = favorites_page_mode
        self.selection_mode_active: bool = False
        self._skip_next_click_activation = False

        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setUniformItemSizes(True)
        self.setMovement(QListView.Movement.Static)
        self.setSelectionMode(QListView.SelectionMode.ExtendedSelection)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(0)
        self.setIconSize(QSize(self._ts, self._ts))
        self.setGridSize(QSize(self._ts + GRID_GAP, self._ts + GRID_GAP))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setStyleSheet("QListView { background: transparent; border: none; outline: none; }")

        self._delegate = PhotoGridDelegate(self)
        self.setItemDelegate(self._delegate)
        self.clicked.connect(self._on_clicked)

    def setModel(self, model) -> None:  # type: ignore[override]
        super().setModel(model)
        if self.selectionModel() is not None:
            self.selectionModel().selectionChanged.connect(self._emit_selection_count)
        self._sync_grid_columns()

    def set_favorite_ids(self, fav_ids: Set[Any]) -> None:
        self.favorite_ids = set(fav_ids)
        self.viewport().update()

    def set_selection_mode(self, active: bool) -> None:
        self.selection_mode_active = active
        if not active:
            self.clearSelection()
        self.viewport().update()

    def selected_rows(self) -> list:
        if self.selectionModel() is None:
            return []
        rows = []
        for idx in self.selectionModel().selectedIndexes():
            r = idx.data(Qt.ItemDataRole.UserRole)
            if r is not None:
                rows.append(r)
        return rows

    def _emit_selection_count(self, *_args) -> None:
        count = len(self.selectionModel().selectedIndexes()) if self.selectionModel() else 0
        self.selection_changed.emit(count)

    def set_hovered_row(self, row: int) -> None:
        if row == self.hovered_row:
            return
        old = self.hovered_row
        self.hovered_row = row
        m = self.model()
        if m is not None:
            if old >= 0:
                self.viewport().update(self.visualRect(m.index(old)))
            if row >= 0:
                self.viewport().update(self.visualRect(m.index(row)))

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position().toPoint()
        idx = self.indexAt(pos)
        row = idx.row() if idx.isValid() else -1
        self.set_hovered_row(row)
        if row >= 0:
            vr = self.visualRect(idx)
            tile_rect = self._delegate.tile_rect_for_option(vr, row)
            if self._delegate._heart_rect(tile_rect).adjusted(-4, -4, 4, 4).contains(pos):
                item_row = idx.data(Qt.ItemDataRole.UserRole)
                rid = item_row["id"] if item_row is not None and "id" in item_row.keys() else None
                is_fav = rid in self.favorite_ids if rid is not None else False
                self.setToolTip("Remove from favorites" if is_fav else "Add to favorites")
            else:
                self.setToolTip("")
        else:
            self.setToolTip("")
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        self.set_hovered_row(-1)
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._skip_next_click_activation = False
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position().toPoint()
            idx = self.indexAt(pos)
            if idx.isValid():
                vr = self.visualRect(idx)
                tile_rect = self._delegate.tile_rect_for_option(vr, idx.row())
                heart_rect = self._delegate._heart_rect(tile_rect)
                if heart_rect.adjusted(-4, -4, 4, 4).contains(pos):
                    row = idx.data(Qt.ItemDataRole.UserRole)
                    if row is not None:
                        self.favorite_toggled.emit(row)
                    self._skip_next_click_activation = True
                    event.accept()
                    return
                if self.selection_mode_active and not (
                    event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
                ):
                    # Toggle single item cleanly in multi-select mode
                    self._skip_next_click_activation = True
                    self.selectionModel().select(
                        idx, self.selectionModel().SelectionFlag.Toggle
                    )
                    event.accept()
                    return
        super().mousePressEvent(event)

    def _on_clicked(self, index: QModelIndex) -> None:
        if self._skip_next_click_activation:
            self._skip_next_click_activation = False
            return
        if not index.isValid():
            return
        # If Ctrl/Shift selecting multiple photos, don't open viewer
        if self.selection_mode_active or (
            len(self.selectionModel().selectedIndexes()) > 1 if self.selectionModel() else False
        ):
            return
        row = index.data(Qt.ItemDataRole.UserRole)
        if row is not None:
            self.photo_activated.emit(row)

    def _sync_grid_columns(self) -> None:
        avail_w = self.width()
        if avail_w <= 0:
            return
        # Reserve 8 px when overlay vertical scrollbar may appear, align rightmost tile to full width
        sb_w = 8 if self.verticalScrollBar().isVisible() else 0
        content_w = max(100, avail_w - sb_w)
        self.setViewportMargins(0, 0, -(GRID_GAP + 8), 0)
        cols = max(2, (content_w + GRID_GAP) // (self._ts + GRID_GAP))
        cell_w = max(100, (content_w + GRID_GAP) // cols)
        thumb_w = cell_w - GRID_GAP
        self._cols = cols
        self._delegate.set_grid_metrics(thumb_w, cols, content_w)
        self.setIconSize(QSize(thumb_w, thumb_w))
        self.setGridSize(QSize(cell_w, cell_w))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_grid_columns()

    def hit_heart_pos_for_row(self, row: int) -> Optional[QPoint]:
        m = self.model()
        if m is None or row < 0 or row >= m.rowCount():
            return None
        vr = self.visualRect(m.index(row))
        tile = self._delegate.tile_rect_for_option(vr, row)
        return self._delegate._heart_rect(tile).center()
