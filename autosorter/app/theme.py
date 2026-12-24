"""
Design system & theme engine for Auto-Sorter.

Calm, native desktop aesthetic (neutral warm greys + restrained blue accent):
- Warm neutral palettes for Dark (#1c1c1e / #232326 / #2c2c30) and Light (#f6f6f7 / #ededf0 / #ffffff)
- 3-level text hierarchy (primary, secondary >= 4.5:1 contrast, disabled)
- Single calm blue accent used strictly for primary button, active sidebar item, focus rings, and progress fill
- Radii: 6 px for controls, 8 px for thumbnails/surfaces, circles only for avatars
- Thin overlay-style scrollbars
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
import weakref
from typing import Optional

from PySide6.QtCore import QObject, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication, QWidget
from shiboken6 import isValid

from autosorter.app.app_settings import app_settings
from autosorter.paths import package_root


# ---------------------------------------------------------------------------
# Design Scales
# ---------------------------------------------------------------------------

SPACE_1 = 4
SPACE_2 = 8
SPACE_3 = 12
SPACE_4 = 16
SPACE_6 = 24

RADIUS_CONTROL = 6
RADIUS_SURFACE = 8

FONT_FAMILY_PRIMARY = '"Segoe UI Variable Text", "Segoe UI", Arial, sans-serif'
FONT_SIZE_PAGE_TITLE = 20
FONT_SIZE_SECTION_TITLE = 13
FONT_SIZE_BODY = 13
FONT_SIZE_CAPTION = 12


# ---------------------------------------------------------------------------
# Color Tokens
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ThemeTokens:
    """Color and surface tokens for Light or Dark mode."""

    name: str
    is_dark: bool

    # Surfaces
    bg_content: str          # Main content canvas
    bg_sidebar: str          # Slightly distinct sidebar shade
    bg_elevated: str         # Inputs, menus, toasts
    bg_hover: str            # Subtle hover tint
    bg_pressed: str          # Subtle pressed tint
    bg_avatar_fallback: str  # Flat neutral circle for initials

    # Subtle hairlines (used sparingly)
    border_hairline: str
    border_control: str

    # 3-level text hierarchy
    text_primary: str
    text_secondary: str      # Captions, counts, paths (>= 4.5:1 contrast)
    text_disabled: str       # Disabled text only
    text_on_accent: str

    # Calm blue accent (primary button, selected sidebar item, focus, progress)
    accent: str
    accent_hover: str
    accent_pressed: str
    accent_tint: str         # ~10% fill for selected sidebar item

    # Semantic feedback (toasts only)
    success: str
    warning: str
    danger: str

    # Thin overlay scrollbar
    scrollbar_idle: str
    scrollbar_hover: str

    # Progress bar track
    progress_track: str


DARK_TOKENS = ThemeTokens(
    name="dark",
    is_dark=True,
    bg_content="#1c1c1e",
    bg_sidebar="#232326",
    bg_elevated="#2c2c30",
    bg_hover="rgba(255, 255, 255, 0.07)",
    bg_pressed="rgba(255, 255, 255, 0.11)",
    bg_avatar_fallback="#3f3f46",
    border_hairline="rgba(255, 255, 255, 0.08)",
    border_control="rgba(255, 255, 255, 0.14)",
    text_primary="#f3f3f4",
    text_secondary="#a8a8b0",
    text_disabled="#5e5e66",
    text_on_accent="#ffffff",
    accent="#3b82f6",
    accent_hover="#60a5fa",
    accent_pressed="#2563eb",
    accent_tint="rgba(59, 130, 246, 0.12)",
    success="#22c55e",
    warning="#f59e0b",
    danger="#ef4444",
    scrollbar_idle="rgba(255, 255, 255, 0.14)",
    scrollbar_hover="rgba(255, 255, 255, 0.30)",
    progress_track="rgba(255, 255, 255, 0.12)",
)

LIGHT_TOKENS = ThemeTokens(
    name="light",
    is_dark=False,
    bg_content="#f6f6f7",
    bg_sidebar="#ededf0",
    bg_elevated="#ffffff",
    bg_hover="rgba(24, 24, 27, 0.06)",
    bg_pressed="rgba(24, 24, 27, 0.10)",
    bg_avatar_fallback="#c4c4cc",
    border_hairline="rgba(24, 24, 27, 0.08)",
    border_control="rgba(24, 24, 27, 0.15)",
    text_primary="#18181b",
    text_secondary="#52525b",
    text_disabled="#a6a6ae",
    text_on_accent="#ffffff",
    accent="#2563eb",
    accent_hover="#3b82f6",
    accent_pressed="#1d4ed8",
    accent_tint="rgba(37, 99, 235, 0.10)",
    success="#16a34a",
    warning="#d97706",
    danger="#dc2626",
    scrollbar_idle="rgba(24, 24, 27, 0.14)",
    scrollbar_hover="rgba(24, 24, 27, 0.30)",
    progress_track="rgba(24, 24, 27, 0.16)",
)


# ---------------------------------------------------------------------------
# Full Application Stylesheet Generator
# ---------------------------------------------------------------------------

def generate_qss(t: ThemeTokens) -> str:
    """Generate the calm, flat QSS for the active ThemeTokens."""
    check_svg = (package_root() / "app" / "assets" / "check_white.svg").as_posix()
    return f"""
/* ==== Base & Typography ==== */
QWidget {{
    font-family: {FONT_FAMILY_PRIMARY};
    font-size: {FONT_SIZE_BODY}px;
    color: {t.text_primary};
}}

QMainWindow, QDialog {{
    background-color: {t.bg_content};
}}

QWidget#AppContentArea, QScrollArea, QScrollArea > QWidget > QWidget {{
    background-color: {t.bg_content};
}}

QScrollArea {{
    border: none;
}}

/* ==== Labels ==== */
QLabel {{
    background: transparent;
    border: none;
}}

QLabel[role="pageTitle"] {{
    font-size: {FONT_SIZE_PAGE_TITLE}px;
    font-weight: 600;
    color: {t.text_primary};
}}

QLabel[role="sectionTitle"] {{
    font-size: {FONT_SIZE_SECTION_TITLE}px;
    font-weight: 600;
    color: {t.text_primary};
}}

QLabel[role="secondary"] {{
    font-size: {FONT_SIZE_BODY}px;
    color: {t.text_secondary};
}}

QLabel[role="caption"] {{
    font-size: {FONT_SIZE_CAPTION}px;
    color: {t.text_secondary};
}}

QLabel[role="disabled"] {{
    font-size: {FONT_SIZE_CAPTION}px;
    color: {t.text_disabled};
}}

/* ==== Sidebar & Top Bar ==== */
QFrame#Sidebar {{
    background-color: {t.bg_sidebar};
    border-right: 1px solid {t.border_hairline};
}}

QFrame#TopBar {{
    background-color: {t.bg_content};
    border-bottom: 1px solid {t.border_hairline};
}}

QFrame#SidebarDivider, QFrame#SectionDivider {{
    background-color: {t.border_hairline};
    border: none;
    max-height: 1px;
    min-height: 1px;
}}

QFrame[navRow="true"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: {RADIUS_CONTROL}px;
}}

QFrame[navRow="true"]:hover, QFrame[navRow="true"][hovered="true"] {{
    background-color: {t.bg_hover};
}}

QFrame[navRow="true"][active="true"] {{
    background-color: {t.accent_tint};
}}

QFrame[navRow="true"]:focus, QFrame[navRow="true"][focused="true"] {{
    border: 1px solid {t.accent};
}}

QPushButton[role="navBtn"] {{
    background-color: transparent;
    border: none;
    border-radius: {RADIUS_CONTROL}px;
    padding: 6px 8px;
    text-align: left;
    color: {t.text_secondary};
    font-weight: 500;
}}

QPushButton[role="navBtn"]:hover {{
    color: {t.text_primary};
}}

QPushButton[role="navBtn"][active="true"] {{
    color: {t.text_primary};
    font-weight: 600;
}}

QPushButton[role="navBtn"]:disabled {{
    color: {t.text_disabled};
    background-color: transparent;
    border: none;
}}

QFrame[navRow="true"]:disabled {{
    background-color: transparent;
}}

QPushButton[role="navBtn"]:focus {{
    outline: none;
}}

/* ==== Interactive borderless items (People strip) ==== */
QFrame[interactive="subtle"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: {RADIUS_SURFACE}px;
}}

QFrame[interactive="subtle"]:hover, QFrame[interactive="subtle"][hovered="true"] {{
    background-color: {t.bg_hover};
}}

QFrame[interactive="subtle"]:focus {{
    border: 1px solid {t.accent};
    outline: none;
}}

/* ==== Toast ==== */
QFrame[surface="toast"] {{
    background-color: {t.bg_elevated};
    border: 1px solid {t.border_control};
    border-radius: {RADIUS_SURFACE}px;
}}

/* ==== Buttons ==== */
QPushButton, QToolButton {{
    background-color: {t.bg_elevated};
    color: {t.text_primary};
    border: 1px solid {t.border_control};
    border-radius: {RADIUS_CONTROL}px;
    padding: 6px 14px;
    font-weight: 500;
}}

QPushButton:hover, QToolButton:hover, QPushButton[hovered="true"] {{
    background-color: {t.bg_hover};
}}

QPushButton:pressed, QToolButton:pressed {{
    background-color: {t.bg_pressed};
}}

QPushButton:focus, QToolButton:focus {{
    border: 1px solid {t.accent};
    outline: none;
}}

QPushButton[role="navBtn"]:focus {{
    border: none;
    outline: none;
}}

QPushButton:disabled, QToolButton:disabled {{
    background-color: transparent;
    color: {t.text_disabled};
    border-color: {t.border_hairline};
}}

QPushButton[variant="primary"] {{
    background-color: {t.accent};
    color: {t.text_on_accent};
    border: 1px solid {t.accent};
    font-weight: 600;
    padding: 6px 16px;
}}

QPushButton[variant="primary"]:hover, QPushButton[variant="primary"][hovered="true"] {{
    background-color: {t.accent_hover};
    border-color: {t.accent_hover};
}}

QPushButton[variant="primary"]:pressed {{
    background-color: {t.accent_pressed};
    border-color: {t.accent_pressed};
}}

QPushButton[variant="primary"]:focus {{
    border: 2px solid {t.text_primary};
}}

QPushButton[variant="primary"]:disabled {{
    background-color: {t.bg_hover};
    color: {t.text_disabled};
    border-color: {t.border_hairline};
}}

QPushButton[variant="link"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: {RADIUS_CONTROL}px;
    padding: 3px 6px;
    font-size: {FONT_SIZE_CAPTION}px;
    color: {t.text_secondary};
    font-weight: 500;
}}

QPushButton[variant="link"]:hover, QPushButton[variant="link"][hovered="true"] {{
    background-color: {t.bg_hover};
    color: {t.text_primary};
}}

QPushButton[variant="link"]:pressed {{
    background-color: {t.bg_pressed};
}}

QPushButton[variant="link"]:focus {{
    border: 1px solid {t.accent};
}}

QPushButton[variant="link"]:disabled {{
    color: {t.text_disabled};
    background-color: transparent;
    border-color: transparent;
}}

QPushButton[variant="link"][edge="right"] {{
    padding: 3px 0px 3px 6px;
}}

QPushButton[variant="link"][edge="left"] {{
    padding: 3px 6px 3px 0px;
}}

QPushButton[variant="icon"] {{
    background-color: transparent;
    border: none;
    border-radius: {RADIUS_CONTROL}px;
    padding: 4px;
}}

QPushButton[variant="icon"]:hover {{
    background-color: {t.bg_hover};
}}

QPushButton[variant="icon"]:focus {{
    border: 1px solid {t.accent};
}}

/* ==== Inputs & Combos ==== */
QLineEdit {{
    background-color: {t.bg_elevated};
    color: {t.text_primary};
    border: 1px solid {t.border_control};
    border-radius: {RADIUS_CONTROL}px;
    padding: 6px 10px;
    selection-background-color: {t.accent};
    selection-color: {t.text_on_accent};
}}

QLineEdit:focus {{
    border: 1px solid {t.accent};
}}

QLineEdit:disabled {{
    color: {t.text_disabled};
    background-color: transparent;
}}

QComboBox {{
    background-color: {t.bg_elevated};
    color: {t.text_primary};
    border: 1px solid {t.border_control};
    border-radius: {RADIUS_CONTROL}px;
    padding: 6px 28px 6px 10px;
}}

QComboBox:focus {{
    border: 1px solid {t.accent};
}}

QComboBox:disabled {{
    color: {t.text_disabled};
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

QComboBox QAbstractItemView {{
    background-color: {t.bg_elevated};
    color: {t.text_primary};
    border: 1px solid {t.border_control};
    border-radius: {RADIUS_SURFACE}px;
    padding: 4px;
    selection-background-color: {t.accent_tint};
    selection-color: {t.text_primary};
}}

/* ==== Progress Bar (thin) ==== */
QProgressBar {{
    background-color: {t.progress_track};
    border: none;
    border-radius: 2px;
    min-height: 4px;
    max-height: 4px;
    text-align: center;
    color: transparent;
}}

QProgressBar::chunk {{
    background-color: {t.accent};
    border-radius: 2px;
}}

/* ==== Radio Buttons & Checkboxes (neutral + single calm accent) ==== */
QRadioButton, QCheckBox {{
    spacing: 8px;
    color: {t.text_primary};
}}

QRadioButton::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 8px;
    border: 1px solid {t.border_control};
    background-color: {t.bg_elevated};
}}

QRadioButton::indicator:hover {{
    border-color: {t.accent};
}}

QRadioButton::indicator:checked {{
    width: 9px;
    height: 9px;
    border-radius: 8px;
    border: 4px solid {t.accent};
    background-color: {t.text_on_accent};
}}

QCheckBox::indicator, QListWidget::indicator {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid {t.border_control};
    background-color: {t.bg_elevated};
}}

QCheckBox::indicator:hover, QListWidget::indicator:hover {{
    border-color: {t.accent};
}}

QCheckBox::indicator:checked, QListWidget::indicator:checked {{
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid {t.accent};
    background-color: {t.accent};
    image: url({check_svg});
}}

/* ==== List Views ==== */
QListView, QListWidget {{
    background-color: transparent;
    border: none;
    outline: none;
}}

/* ==== Context Menus & Tooltips ==== */
QMenu {{
    background-color: {t.bg_elevated};
    color: {t.text_primary};
    border: 1px solid {t.border_control};
    border-radius: {RADIUS_SURFACE}px;
    padding: 4px;
    font-size: {FONT_SIZE_BODY}px;
}}

QMenu::item {{
    padding: 6px 16px;
    border-radius: {RADIUS_CONTROL}px;
}}

QMenu::item:selected {{
    background-color: {t.accent_tint};
    color: {t.text_primary};
}}

QMenu::item:disabled {{
    color: {t.text_secondary};
}}

QMenu::separator {{
    height: 1px;
    background-color: {t.border_hairline};
    margin: 4px 8px;
}}

QToolTip {{
    background-color: {t.bg_elevated};
    color: {t.text_primary};
    border: 1px solid {t.border_control};
    border-radius: {RADIUS_CONTROL}px;
    padding: 4px 8px;
    font-size: {FONT_SIZE_CAPTION}px;
}}

/* ==== Thin Overlay-Style Scrollbars ==== */
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 2px 1px 2px 1px;
}}

QScrollBar::handle:vertical {{
    background-color: {t.scrollbar_idle};
    border-radius: 3px;
    min-height: 28px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: {t.scrollbar_hover};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0px;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 6px;
    margin: 1px 2px 1px 2px;
}}

QScrollBar::handle:horizontal {{
    background-color: {t.scrollbar_idle};
    border-radius: 3px;
    min-width: 28px;
}}

QScrollBar::handle:horizontal:hover {{
    background-color: {t.scrollbar_hover};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
    width: 0px;
}}
"""


# ---------------------------------------------------------------------------
# System Theme Detection + Windows DWM Titlebar
# ---------------------------------------------------------------------------

def detect_system_dark() -> bool:
    """Detect OS dark mode using Qt hints (with Windows registry fallback)."""
    app = QApplication.instance()
    if app is not None:
        try:
            scheme = app.styleHints().colorScheme()
            if scheme == Qt.ColorScheme.Dark:
                return True
            if scheme == Qt.ColorScheme.Light:
                return False
        except Exception:
            pass

    if sys.platform == "win32":
        try:
            import winreg
            key_path = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
                value, _ = winreg.QueryValueEx(key, "AppsUseLightTheme")
                return int(value) == 0
        except Exception:
            pass

    return True


def apply_windows_backdrop(widget: QWidget, is_dark: bool) -> None:
    """Set Windows 10/11 immersive dark/light titlebar with safe fallback."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(widget.winId())
        if not hwnd:
            return
        dwmapi = ctypes.windll.dwmapi
        dark_val = ctypes.c_int(1 if is_dark else 0)
        hr = dwmapi.DwmSetWindowAttribute(
            hwnd, 20, ctypes.byref(dark_val), ctypes.sizeof(dark_val)
        )
        if hr != 0:
            dwmapi.DwmSetWindowAttribute(
                hwnd, 19, ctypes.byref(dark_val), ctypes.sizeof(dark_val)
            )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Runtime Theme Manager (persisted via QSettings)
# ---------------------------------------------------------------------------

class ThemeManager(QObject):
    """Process-wide theme controller supporting Light, Dark, and Follow system."""

    theme_changed = Signal(object)

    PREF_SYSTEM = "system"
    PREF_LIGHT = "light"
    PREF_DARK = "dark"

    def __init__(self) -> None:
        super().__init__()
        self._preference = self._load_preference()
        self._tokens = self._resolve_tokens(self._preference)
        self._hooked_system = False

    def _settings(self) -> QSettings:
        return app_settings()

    def _load_preference(self) -> str:
        val = str(
            self._settings().value("ui/theme", self.PREF_SYSTEM) or self.PREF_SYSTEM
        ).lower()
        if val in (self.PREF_SYSTEM, self.PREF_LIGHT, self.PREF_DARK):
            return val
        return self.PREF_SYSTEM

    def _resolve_tokens(self, pref: str) -> ThemeTokens:
        if pref == self.PREF_LIGHT:
            return LIGHT_TOKENS
        if pref == self.PREF_DARK:
            return DARK_TOKENS
        return DARK_TOKENS if detect_system_dark() else LIGHT_TOKENS

    @property
    def preference(self) -> str:
        return self._preference

    @property
    def tokens(self) -> ThemeTokens:
        return self._tokens

    def set_preference(self, pref: str) -> None:
        if pref not in (self.PREF_SYSTEM, self.PREF_LIGHT, self.PREF_DARK):
            pref = self.PREF_SYSTEM
        self._preference = pref
        self._settings().setValue("ui/theme", pref)
        self.apply_to_app()

    def apply_to_app(self, app: Optional[QApplication] = None) -> ThemeTokens:
        app = app or QApplication.instance()
        self._tokens = self._resolve_tokens(self._preference)
        t = self._tokens

        if app is not None:
            if not self._hooked_system:
                self._hooked_system = True
                try:
                    app.styleHints().colorSchemeChanged.connect(
                        self._on_system_scheme_changed
                    )
                except Exception:
                    pass

            families = set(QFontDatabase.families())
            chosen_family = (
                "Segoe UI Variable Text"
                if "Segoe UI Variable Text" in families
                else "Segoe UI"
            )
            font = QFont(chosen_family)
            font.setPointSize(10)
            app.setFont(font)

            pal = app.palette()
            pal.setColor(QPalette.ColorRole.Window, QColor(t.bg_content))
            pal.setColor(QPalette.ColorRole.WindowText, QColor(t.text_primary))
            pal.setColor(QPalette.ColorRole.Base, QColor(t.bg_content))
            pal.setColor(QPalette.ColorRole.Text, QColor(t.text_primary))
            pal.setColor(QPalette.ColorRole.ButtonText, QColor(t.text_primary))
            pal.setColor(QPalette.ColorRole.Highlight, QColor(t.accent))
            pal.setColor(QPalette.ColorRole.HighlightedText, QColor(t.text_on_accent))
            app.setPalette(pal)

            app.setStyleSheet(generate_qss(t))
            for w in app.topLevelWidgets():
                apply_windows_backdrop(w, t.is_dark)

        self.theme_changed.emit(t)
        return t

    def _on_system_scheme_changed(self, *_args) -> None:
        if self._preference == self.PREF_SYSTEM:
            self.apply_to_app()


_theme_manager: Optional[ThemeManager] = None


def get_theme_manager() -> ThemeManager:
    global _theme_manager
    if _theme_manager is None:
        _theme_manager = ThemeManager()
    return _theme_manager


def connect_theme_changed(widget: QObject, method_name: str) -> None:
    """Call ``widget.<method_name>(tokens)`` whenever the theme changes, safely.

    The ThemeManager is a process-wide singleton, while cards/tiles are created and destroyed
    constantly. Connecting their bound methods directly would keep every destroyed widget's
    Python wrapper alive, and a later theme switch could call into an already-deleted C++
    object (``RuntimeError``). This helper holds only a weak reference to the widget, ignores
    the signal if the widget is gone, and disconnects itself when the widget is destroyed.
    """
    manager = get_theme_manager()
    ref = weakref.ref(widget)

    def _forward(tokens) -> None:
        target = ref()
        if target is not None and isValid(target):
            getattr(target, method_name)(tokens)

    def _disconnect(*_args) -> None:
        try:
            manager.theme_changed.disconnect(_forward)
        except (RuntimeError, TypeError):
            pass

    manager.theme_changed.connect(_forward)
    widget.destroyed.connect(_disconnect)


# Legacy compatibility aliases
STYLE_MUTED_LABEL = "color: #a8a8b0;"
STYLE_HINT_LABEL = "font-size: 12px; color: #a8a8b0;"
STYLE_STATUS_BAR = "color: #a8a8b0; padding-top: 4px;"
STYLE_CARD_ICON_BTN = "border: none; font-size: 14px; padding: 0;"
STYLE_SECTION_TITLE = "font-size: 13px; font-weight: 600;"
STYLE_PERSON_COUNT = "font-size: 12px; color: #a8a8b0;"
STYLE_SMALL_BTN = "font-size: 12px; padding: 3px 10px;"
