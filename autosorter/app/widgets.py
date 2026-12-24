"""
Quiet, native UI primitives for Auto-Sorter.

Includes:
- ElidedLabel: DPI-safe elided single-line label (never clips or pushes width)
- AvatarLabel: circular face thumbnail with flat neutral initials fallback
- EmptyStateWidget: borderless centered empty state with one line + one action
- ToastBanner: quiet non-blocking notification with optional Undo
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPixmap, QPixmapCache
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from autosorter.app.icons import get_icon_pixmap
from autosorter.app.theme import ThemeTokens, connect_theme_changed, get_theme_manager


def _initials_for_name(name: str) -> str:
    parts = [p for p in name.strip().split() if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


class ElidedLabel(QLabel):
    """Single-line label that elides automatically without forcing layout overflow."""

    def __init__(
        self,
        text: str = "",
        mode: Qt.TextElideMode = Qt.TextElideMode.ElideRight,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(text, parent)
        self._full_text = text
        self._elide_mode = mode
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(24)

    def setText(self, text: str) -> None:
        self._full_text = text or ""
        self._update_elided()

    def fullText(self) -> str:
        return self._full_text

    def minimumSizeHint(self) -> QSize:
        h = self.fontMetrics().height()
        return QSize(24, h)

    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        return QSize(min(420, fm.horizontalAdvance(self._full_text) + 12), fm.height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_elided()

    def _update_elided(self) -> None:
        w = max(20, self.width())
        elided = self.fontMetrics().elidedText(self._full_text, self._elide_mode, w)
        super().setText(elided)


class AvatarLabel(QLabel):
    """Circular face thumbnail with flat neutral initials circle when no thumbnail exists."""

    def __init__(self, size: int = 60, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._size = size
        self._thumb_path: Optional[str] = None
        self._display_name: str = ""
        self.setFixedSize(size, size)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        connect_theme_changed(self, "_on_theme_changed")

    def _on_theme_changed(self, _tokens: ThemeTokens) -> None:
        self.set_person(self._thumb_path, self._display_name)

    def set_image_path(self, thumb_path: Optional[str], display_name: str = "") -> None:
        self.set_person(thumb_path, display_name)

    def set_person(self, thumb_path: Optional[str], display_name: str = "") -> None:
        self._thumb_path = thumb_path
        self._display_name = display_name
        if thumb_path and Path(thumb_path).is_file():
            cache_key = f"avatar_v2:{self._size}:{thumb_path}"
            pm = QPixmapCache.find(cache_key)
            if pm is None or pm.isNull():
                raw = QPixmap(thumb_path)
                if not raw.isNull():
                    pm = self._make_circle_pixmap(raw, self._size)
                    QPixmapCache.insert(cache_key, pm)
            if pm is not None and not pm.isNull():
                self.setPixmap(pm)
                return

        self.setPixmap(self._make_initials_pixmap(self._size, display_name))

    @staticmethod
    def _make_circle_pixmap(src: QPixmap, diameter: int) -> QPixmap:
        scaled = src.scaled(
            diameter,
            diameter,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        cx = max(0, (scaled.width() - diameter) // 2)
        cy = max(0, (scaled.height() - diameter) // 2)
        cropped = scaled.copy(cx, cy, diameter, diameter)

        out = QPixmap(diameter, diameter)
        out.fill(Qt.GlobalColor.transparent)
        painter = QPainter(out)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        clip = QPainterPath()
        clip.addEllipse(0, 0, diameter, diameter)
        painter.setClipPath(clip)
        painter.drawPixmap(0, 0, cropped)
        painter.end()
        return out

    @staticmethod
    def _make_initials_pixmap(diameter: int, display_name: str) -> QPixmap:
        t = get_theme_manager().tokens
        out = QPixmap(diameter, diameter)
        out.fill(Qt.GlobalColor.transparent)
        painter = QPainter(out)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(t.bg_avatar_fallback))
        painter.drawEllipse(0, 0, diameter, diameter)

        initials = _initials_for_name(display_name)
        font = QFont()
        font.setPixelSize(max(12, diameter // 3))
        font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(font)
        painter.setPen(QColor(t.text_primary))
        painter.drawText(out.rect(), Qt.AlignmentFlag.AlignCenter, initials)
        painter.end()
        return out


class EmptyStateWidget(QWidget):
    """Borderless centered empty state: single plain line + one action button."""

    action_triggered = Signal()

    def __init__(
        self,
        message: str,
        action_text: Optional[str] = None,
        max_text_width: int = 440,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 32, 24, 32)
        outer.setSpacing(12)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._msg_lbl = QLabel(message)
        self._msg_lbl.setProperty("role", "secondary")
        self._msg_lbl.setWordWrap(True)
        self._msg_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._msg_lbl.setMaximumWidth(max_text_width)
        outer.addWidget(self._msg_lbl, alignment=Qt.AlignmentFlag.AlignCenter)

        self._action_btn = QPushButton(action_text or "", self)  # without a parent it opens as a window
        self._action_btn.setProperty("variant", "primary")
        self._action_btn.setVisible(bool(action_text))
        self._action_btn.clicked.connect(self.action_triggered.emit)
        outer.addWidget(self._action_btn, alignment=Qt.AlignmentFlag.AlignCenter)

    def set_content(self, message: str, action_text: Optional[str] = None) -> None:
        self._msg_lbl.setText(message)
        if action_text is not None:
            self._action_btn.setText(action_text)
            self._action_btn.setVisible(bool(action_text))


def friendly_export_error(raw: str) -> str:
    low = (raw or "").lower()
    if "permission" in low or "access is denied" in low:
        return "Cannot write to that folder. Choose another folder or check folder permissions."
    if "space" in low or "disk full" in low:
        return "Not enough free disk space in the destination folder."
    if "not found" in low or "no such file" in low:
        return "The photo or destination folder could not be found."
    return "Could not complete the export. Please verify the destination folder and try again."


def person_label_map(persons: Iterable[Any]) -> Dict[int, str]:
    """Return consistent display labels: user-set names or 'Unnamed 1', 'Unnamed 2'."""
    labels: Dict[int, str] = {}
    unnamed_seq = 1
    for p in sorted(persons, key=lambda r: r["id"]):
        if p["name_is_user_set"]:
            labels[p["id"]] = p["display_name"]
        else:
            labels[p["id"]] = f"Unnamed {unnamed_seq}"
            unnamed_seq += 1
    return labels


class PageHeader(QWidget):
    """Shared page header bar with title, live count, and optional right-side actions."""

    def __init__(
        self,
        title: str,
        count_text: str = "",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setMinimumHeight(34)
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(10)

        self.title_lbl = QLabel(title)
        self.title_lbl.setProperty("role", "pageTitle")
        self._layout.addWidget(self.title_lbl, alignment=Qt.AlignmentFlag.AlignBaseline)

        self.count_lbl = QLabel(count_text, self)
        self.count_lbl.setProperty("role", "caption")
        self.count_lbl.setVisible(bool(count_text))
        self._layout.addWidget(self.count_lbl, alignment=Qt.AlignmentFlag.AlignBaseline)

        self._layout.addStretch(1)

    def set_title(self, text: str) -> None:
        self.title_lbl.setText(text)

    def set_count(self, text: str) -> None:
        self.count_lbl.setText(text)
        self.count_lbl.setVisible(bool(text))

    def add_action(self, widget: QWidget) -> None:
        self._layout.addWidget(widget, alignment=Qt.AlignmentFlag.AlignVCenter)


class ToastBanner(QFrame):
    """Quiet flat toast notification with optional Undo (zero idle timers)."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setProperty("surface", "toast")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._undo_cb: Optional[Callable[[], None]] = None

        row = QHBoxLayout(self)
        row.setContentsMargins(14, 10, 10, 10)
        row.setSpacing(10)

        self._msg = QLabel("")
        self._msg.setWordWrap(True)
        self._msg.setMaximumWidth(340)
        row.addWidget(self._msg, stretch=1)

        self._undo_btn = QPushButton("Undo")
        self._undo_btn.setProperty("variant", "link")
        self._undo_btn.setVisible(False)
        self._undo_btn.clicked.connect(self._on_undo)
        row.addWidget(self._undo_btn)

        self._close_btn = QPushButton()
        self._close_btn.setProperty("variant", "icon")
        self._close_btn.setFixedSize(24, 24)
        self._close_btn.setToolTip("Dismiss")
        self._close_btn.clicked.connect(self.dismiss)
        row.addWidget(self._close_btn)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.dismiss)

        self.hide()

    def show_message(
        self,
        message: str,
        kind: str = "info",
        duration_ms: int = 4000,
        undo_callback: Optional[Callable[[], None]] = None,
        action_text: str = "Undo",
    ) -> None:
        t = get_theme_manager().tokens
        self._close_btn.setIcon(get_icon_pixmap("close", 14, t.text_secondary))
        self._msg.setText(message)
        self._undo_cb = undo_callback
        self._undo_btn.setText(action_text)
        self._undo_btn.setVisible(undo_callback is not None)

        self.adjustSize()
        self.reposition()
        self.show()
        self.raise_()
        self._timer.start(duration_ms)

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self.adjustSize()
        w = max(240, min(420, self.sizeHint().width()))
        h = self.sizeHint().height()
        self.setFixedWidth(w)
        self.move(max(16, parent.width() - w - 20), max(16, parent.height() - h - 20))

    def _on_undo(self) -> None:
        cb = self._undo_cb
        self.dismiss()
        if cb is not None:
            cb()

    def dismiss(self) -> None:
        self._timer.stop()
        self._undo_cb = None
        self.hide()
