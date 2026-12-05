"""
Reusable glassy UI primitives for Auto-Sorter.

All components avoid QGraphicsBlurEffect and per-frame shadow effects so
CPU and RAM stay low on 4 GB integrated-graphics PCs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPixmap, QPixmapCache
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from autosorter.app.icons import get_icon_pixmap
from autosorter.app.theme import ThemeTokens, get_theme_manager


class GlassCard(QFrame):
    """Translucent layered card styled purely via QSS properties."""

    def __init__(self, card_role: str = "glass", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("card", card_role)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)


class StatCard(QFrame):
    """Compact clickable dashboard metric card with keyboard support."""

    clicked = Signal()

    def __init__(
        self,
        icon_name: str,
        label: str,
        value: str = "0",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self.setProperty("card", "stat")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setMinimumHeight(72)

        root = QHBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 10)
        root.setSpacing(12)

        self._icon_badge = QLabel()
        self._icon_badge.setFixedSize(40, 40)
        self._icon_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon_badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        root.addWidget(self._icon_badge)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)

        self._value_label = QLabel(value)
        self._value_label.setProperty("role", "pageTitle")
        self._value_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        text_col.addWidget(self._value_label)

        self._title_label = QLabel(label)
        self._title_label.setProperty("role", "caption")
        self._title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        text_col.addWidget(self._title_label)

        root.addLayout(text_col, stretch=1)

        tm = get_theme_manager()
        tm.theme_changed.connect(self.apply_theme)
        self.apply_theme(tm.tokens)

    def set_value(self, value: str) -> None:
        self._value_label.setText(value)

    def apply_theme(self, tokens: ThemeTokens) -> None:
        self._icon_badge.setStyleSheet(
            f"background-color: {tokens.accent_soft}; "
            f"border: 1px solid {tokens.accent_border}; "
            "border-radius: 10px;"
        )
        self._icon_badge.setPixmap(get_icon_pixmap(self._icon_name, 20, tokens.accent))

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit()
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit()
            return
        super().keyPressEvent(event)


class StageStepper(QWidget):
    """4-stage horizontal stepper for pipeline progress (Scan, Detect, Recognize, Group)."""

    STAGES = ("Scan", "Detect", "Recognize", "Group")

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._active_stage = 0  # 1..4 when running
        self._dots: list[QLabel] = []
        self._names: list[QLabel] = []
        self._lines: list[QFrame] = []

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 4)
        layout.setSpacing(8)

        for idx, name in enumerate(self.STAGES, start=1):
            step_box = QHBoxLayout()
            step_box.setSpacing(6)

            dot = QLabel(str(idx))
            dot.setFixedSize(22, 22)
            dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
            step_box.addWidget(dot)

            lbl = QLabel(name)
            step_box.addWidget(lbl)

            self._dots.append(dot)
            self._names.append(lbl)
            layout.addLayout(step_box)

            if idx < len(self.STAGES):
                line = QFrame()
                line.setFixedHeight(2)
                line.setMinimumWidth(18)
                self._lines.append(line)
                layout.addWidget(line, stretch=1)

        tm = get_theme_manager()
        tm.theme_changed.connect(self._refresh_styles)
        self._refresh_styles(tm.tokens)

    def set_stage(self, stage_num: int) -> None:
        self._active_stage = max(0, min(len(self.STAGES) + 1, stage_num))
        self._refresh_styles(get_theme_manager().tokens)

    def _refresh_styles(self, t: ThemeTokens) -> None:
        for i, (dot, lbl) in enumerate(zip(self._dots, self._names), start=1):
            if i < self._active_stage:
                # Done
                dot.setText("✓")
                dot.setStyleSheet(
                    f"background-color: {t.success_soft}; color: {t.success}; "
                    f"border: 1px solid {t.success}; border-radius: 11px; "
                    "font-size: 11px; font-weight: 700;"
                )
                lbl.setStyleSheet(f"color: {t.text_primary}; font-size: 12px; font-weight: 600;")
            elif i == self._active_stage:
                # Active
                dot.setText(str(i))
                dot.setStyleSheet(
                    f"background-color: {t.accent}; color: {t.text_on_accent}; "
                    f"border: 1px solid {t.accent}; border-radius: 11px; "
                    "font-size: 11px; font-weight: 700;"
                )
                lbl.setStyleSheet(f"color: {t.text_primary}; font-size: 12px; font-weight: 700;")
            else:
                # Pending
                dot.setText(str(i))
                dot.setStyleSheet(
                    f"background-color: {t.bg_subtle}; color: {t.text_muted}; "
                    f"border: 1px solid {t.border_default}; border-radius: 11px; "
                    "font-size: 11px; font-weight: 600;"
                )
                lbl.setStyleSheet(f"color: {t.text_muted}; font-size: 12px;")

        for idx, line in enumerate(self._lines, start=1):
            color = t.success if idx < self._active_stage else t.border_default
            line.setStyleSheet(f"background-color: {color}; border: none;")


class AvatarLabel(QLabel):
    """Circular face thumbnail label with cached circular clipping."""

    def __init__(self, size: int = 64, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._size = size
        self._thumb_path: Optional[str] = None
        self.setFixedSize(size, size)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tm = get_theme_manager()
        tm.theme_changed.connect(self._on_theme_changed)
        self._apply_ring(tm.tokens)
        self.set_image_path(None)

    def _on_theme_changed(self, tokens: ThemeTokens) -> None:
        self._apply_ring(tokens)
        if not self._thumb_path:
            self.set_image_path(None)

    def _apply_ring(self, tokens: ThemeTokens) -> None:
        r = self._size // 2
        self.setStyleSheet(
            f"background-color: {tokens.bg_subtle}; "
            f"border: 2px solid {tokens.border_default}; "
            f"border-radius: {r}px;"
        )

    def set_image_path(self, thumb_path: Optional[str]) -> None:
        self._thumb_path = thumb_path
        if thumb_path and Path(thumb_path).is_file():
            cache_key = f"avatar:{self._size}:{thumb_path}"
            pm = QPixmapCache.find(cache_key)
            if pm is None or pm.isNull():
                raw = QPixmap(thumb_path)
                if not raw.isNull():
                    pm = self._make_circle_pixmap(raw, self._size - 4)
                    QPixmapCache.insert(cache_key, pm)
            if pm is not None and not pm.isNull():
                self.setPixmap(pm)
                return

        t = get_theme_manager().tokens
        self.setPixmap(get_icon_pixmap("person", max(20, self._size // 2), t.icon_muted))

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


class EmptyStateWidget(GlassCard):
    """Friendly empty state with icon, title, explanation, and one clear action."""

    action_triggered = Signal()

    def __init__(
        self,
        icon_name: str,
        title: str,
        description: str,
        action_text: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(card_role="glass", parent=parent)
        self._icon_name = icon_name

        outer = QVBoxLayout(self)
        outer.setContentsMargins(32, 36, 32, 36)
        outer.setSpacing(12)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._icon_holder = QLabel()
        self._icon_holder.setFixedSize(56, 56)
        self._icon_holder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self._icon_holder, alignment=Qt.AlignmentFlag.AlignCenter)

        self._title_lbl = QLabel(title)
        self._title_lbl.setProperty("role", "sectionTitle")
        self._title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self._title_lbl)

        self._desc_lbl = QLabel(description)
        self._desc_lbl.setProperty("role", "secondary")
        self._desc_lbl.setWordWrap(True)
        self._desc_lbl.setMaximumWidth(420)
        self._desc_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        outer.addWidget(self._desc_lbl)

        self._action_btn = QPushButton(action_text or "")
        self._action_btn.setProperty("variant", "primary")
        self._action_btn.setVisible(bool(action_text))
        self._action_btn.clicked.connect(self.action_triggered.emit)
        outer.addWidget(self._action_btn, alignment=Qt.AlignmentFlag.AlignCenter)

        tm = get_theme_manager()
        tm.theme_changed.connect(self.apply_theme)
        self.apply_theme(tm.tokens)

    def set_content(
        self,
        title: Optional[str] = None,
        description: Optional[str] = None,
        action_text: Optional[str] = None,
    ) -> None:
        if title is not None:
            self._title_lbl.setText(title)
        if description is not None:
            self._desc_lbl.setText(description)
        if action_text is not None:
            self._action_btn.setText(action_text)
            self._action_btn.setVisible(bool(action_text))

    def apply_theme(self, t: ThemeTokens) -> None:
        self._icon_holder.setStyleSheet(
            f"background-color: {t.accent_soft}; "
            f"border: 1px solid {t.accent_border}; "
            "border-radius: 28px;"
        )
        self._icon_holder.setPixmap(get_icon_pixmap(self._icon_name, 26, t.accent))


class ToastBanner(QFrame):
    """Non-blocking toast notification with optional Undo button (zero idle timers)."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setProperty("card", "toast")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._undo_cb: Optional[Callable[[], None]] = None

        row = QHBoxLayout(self)
        row.setContentsMargins(14, 10, 12, 10)
        row.setSpacing(10)

        self._dot = QLabel()
        self._dot.setFixedSize(10, 10)
        row.addWidget(self._dot)

        self._msg = QLabel("")
        self._msg.setWordWrap(True)
        self._msg.setMaximumWidth(360)
        row.addWidget(self._msg, stretch=1)

        self._undo_btn = QPushButton("Undo")
        self._undo_btn.setProperty("variant", "ghost")
        self._undo_btn.setVisible(False)
        self._undo_btn.clicked.connect(self._on_undo)
        row.addWidget(self._undo_btn)

        self._close_btn = QPushButton()
        self._close_btn.setProperty("variant", "icon")
        self._close_btn.setFixedSize(24, 24)
        self._close_btn.setToolTip("Dismiss notification")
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
    ) -> None:
        t = get_theme_manager().tokens
        color = {
            "success": t.success,
            "warning": t.warning,
            "error": t.danger,
        }.get(kind, t.accent)

        self._dot.setStyleSheet(f"background-color: {color}; border-radius: 5px;")
        self._close_btn.setIcon(get_icon_pixmap("close", 12, t.icon_muted))
        self._msg.setText(message)
        self._undo_cb = undo_callback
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
        w = max(260, min(460, self.sizeHint().width()))
        h = self.sizeHint().height()
        self.setFixedWidth(w)
        self.move(max(16, parent.width() - w - 24), max(16, parent.height() - h - 24))

    def _on_undo(self) -> None:
        cb = self._undo_cb
        self.dismiss()
        if cb is not None:
            cb()

    def dismiss(self) -> None:
        self._timer.stop()
        self._undo_cb = None
        self.hide()
