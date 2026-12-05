"""
Design system & theme engine for Auto-Sorter.

Provides:
- Spacing scale (4 / 8 / 12 / 16 / 24)
- Radius scale (8 / 12 / 16)
- Type scale (Segoe UI Variable / Segoe UI hierarchy)
- Light & Dark glassy color tokens (rgba surfaces, subtle gradients, 1px borders)
- Single indigo/violet accent color used consistently across primary & active states
- Full QSS generator (`generate_qss`)
- Instant runtime theme switching (`ThemeManager`) persisted via QSettings
- Optional Windows 11 DWM dark titlebar & Mica backdrop helper with safe fallback
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
from typing import Optional

from PySide6.QtCore import QObject, QSettings, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication, QWidget


# ---------------------------------------------------------------------------
# Design Scales
# ---------------------------------------------------------------------------

SPACE_1 = 4
SPACE_2 = 8
SPACE_3 = 12
SPACE_4 = 16
SPACE_6 = 24

RADIUS_SM = 8
RADIUS_MD = 12
RADIUS_LG = 16

FONT_FAMILY_PRIMARY = '"Segoe UI Variable Text", "Segoe UI", Arial, sans-serif'
FONT_SIZE_DISPLAY = 24
FONT_SIZE_PAGE_TITLE = 20
FONT_SIZE_SECTION_TITLE = 15
FONT_SIZE_BODY = 13
FONT_SIZE_CAPTION = 11


# ---------------------------------------------------------------------------
# Color Tokens
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ThemeTokens:
    """Color and surface tokens for a single theme mode."""

    name: str  # "light" or "dark"
    is_dark: bool

    # Window & structural layers
    bg_window_top: str
    bg_window_bottom: str
    bg_sidebar: str
    bg_topbar: str
    bg_surface: str          # Translucent card surface
    bg_surface_elevated: str
    bg_surface_hover: str
    bg_surface_pressed: str
    bg_input: str
    bg_subtle: str
    bg_tooltip: str
    bg_viewer: str

    # Borders (white ~10-18% in dark, black ~6-10% in light)
    border_subtle: str
    border_default: str
    border_strong: str

    # Text hierarchy
    text_primary: str
    text_secondary: str
    text_muted: str
    text_disabled: str
    text_on_accent: str

    # Single accent family (Indigo / Violet)
    accent: str
    accent_hover: str
    accent_pressed: str
    accent_soft: str         # Translucent pill / glow
    accent_border: str
    accent_secondary: str    # Violet gradient partner

    # Semantic status
    success: str
    success_soft: str
    warning: str
    warning_soft: str
    danger: str
    danger_hover: str
    danger_soft: str

    # Scrollbar
    scrollbar_handle: str
    scrollbar_handle_hover: str

    # Icon tint
    icon_primary: str
    icon_muted: str


DARK_TOKENS = ThemeTokens(
    name="dark",
    is_dark=True,
    bg_window_top="#0E111A",
    bg_window_bottom="#151927",
    bg_sidebar="rgba(22, 26, 39, 0.88)",
    bg_topbar="rgba(20, 24, 36, 0.82)",
    bg_surface="rgba(32, 37, 54, 0.72)",
    bg_surface_elevated="rgba(42, 48, 69, 0.86)",
    bg_surface_hover="rgba(255, 255, 255, 0.08)",
    bg_surface_pressed="rgba(255, 255, 255, 0.04)",
    bg_input="rgba(16, 19, 30, 0.78)",
    bg_subtle="rgba(255, 255, 255, 0.05)",
    bg_tooltip="#1E2333",
    bg_viewer="#0B0D14",
    border_subtle="rgba(255, 255, 255, 0.08)",
    border_default="rgba(255, 255, 255, 0.13)",
    border_strong="rgba(255, 255, 255, 0.20)",
    text_primary="#F1F4FA",
    text_secondary="#B8C1D4",
    text_muted="#8792A8",
    text_disabled="#555E73",
    text_on_accent="#FFFFFF",
    accent="#6366F1",
    accent_hover="#7578F7",
    accent_pressed="#4F46E5",
    accent_soft="rgba(99, 102, 241, 0.20)",
    accent_border="rgba(129, 140, 248, 0.55)",
    accent_secondary="#8B5CF6",
    success="#22C55E",
    success_soft="rgba(34, 197, 94, 0.16)",
    warning="#F59E0B",
    warning_soft="rgba(245, 158, 11, 0.16)",
    danger="#EF4444",
    danger_hover="#F87171",
    danger_soft="rgba(239, 68, 68, 0.16)",
    scrollbar_handle="rgba(255, 255, 255, 0.16)",
    scrollbar_handle_hover="rgba(255, 255, 255, 0.28)",
    icon_primary="#E6EBF5",
    icon_muted="#8E99B0",
)

LIGHT_TOKENS = ThemeTokens(
    name="light",
    is_dark=False,
    bg_window_top="#F3F5FB",
    bg_window_bottom="#EAEFF8",
    bg_sidebar="rgba(255, 255, 255, 0.78)",
    bg_topbar="rgba(255, 255, 255, 0.74)",
    bg_surface="rgba(255, 255, 255, 0.78)",
    bg_surface_elevated="rgba(255, 255, 255, 0.94)",
    bg_surface_hover="rgba(15, 23, 42, 0.05)",
    bg_surface_pressed="rgba(15, 23, 42, 0.09)",
    bg_input="rgba(255, 255, 255, 0.92)",
    bg_subtle="rgba(15, 23, 42, 0.04)",
    bg_tooltip="#FFFFFF",
    bg_viewer="#0B0D14",
    border_subtle="rgba(15, 23, 42, 0.06)",
    border_default="rgba(15, 23, 42, 0.10)",
    border_strong="rgba(15, 23, 42, 0.18)",
    text_primary="#111827",
    text_secondary="#4B5563",
    text_muted="#6B7280",
    text_disabled="#9CA3AF",
    text_on_accent="#FFFFFF",
    accent="#4F46E5",
    accent_hover="#6366F1",
    accent_pressed="#4338CA",
    accent_soft="rgba(79, 70, 229, 0.12)",
    accent_border="rgba(79, 70, 229, 0.45)",
    accent_secondary="#7C3AED",
    success="#16A34A",
    success_soft="rgba(22, 163, 74, 0.12)",
    warning="#D97706",
    warning_soft="rgba(217, 119, 6, 0.12)",
    danger="#DC2626",
    danger_hover="#EF4444",
    danger_soft="rgba(220, 38, 38, 0.12)",
    scrollbar_handle="rgba(15, 23, 42, 0.16)",
    scrollbar_handle_hover="rgba(15, 23, 42, 0.28)",
    icon_primary="#1F2937",
    icon_muted="#6B7280",
)


# ---------------------------------------------------------------------------
# Full Application Stylesheet Generator
# ---------------------------------------------------------------------------

def generate_qss(t: ThemeTokens) -> str:
    """Generate the full Qt Style Sheet for the given ThemeTokens."""
    return f"""
/* ==== Base & Typography ==== */
QWidget {{
    font-family: {FONT_FAMILY_PRIMARY};
    font-size: {FONT_SIZE_BODY}px;
    color: {t.text_primary};
}}

QMainWindow, QDialog {{
    background: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 1,
        stop: 0 {t.bg_window_top},
        stop: 1 {t.bg_window_bottom}
    );
}}

QWidget#AppContentArea, QScrollArea, QScrollArea > QWidget > QWidget {{
    background: transparent;
}}

QScrollArea {{
    border: none;
}}

/* ==== Labels (Type Hierarchy) ==== */
QLabel {{
    background: transparent;
    border: none;
}}

QLabel[role="display"] {{
    font-size: {FONT_SIZE_DISPLAY}px;
    font-weight: 700;
    color: {t.text_primary};
}}

QLabel[role="pageTitle"] {{
    font-size: {FONT_SIZE_PAGE_TITLE}px;
    font-weight: 700;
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
    color: {t.text_muted};
}}

QLabel[role="muted"] {{
    color: {t.text_muted};
}}

/* ==== Shell: Sidebar & Top Bar ==== */
QFrame#Sidebar {{
    background-color: {t.bg_sidebar};
    border-right: 1px solid {t.border_default};
}}

QFrame#TopBar {{
    background-color: {t.bg_topbar};
    border-bottom: 1px solid {t.border_subtle};
}}

QFrame#SidebarDivider {{
    background-color: {t.border_subtle};
    max-height: 1px;
    min-height: 1px;
}}

QPushButton[role="nav"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: {RADIUS_SM}px;
    padding: 8px 12px;
    text-align: left;
    color: {t.text_secondary};
    font-weight: 500;
}}

QPushButton[role="nav"]:hover {{
    background-color: {t.bg_surface_hover};
    color: {t.text_primary};
}}

QPushButton[role="nav"]:pressed {{
    background-color: {t.bg_surface_pressed};
}}

QPushButton[role="nav"]:focus {{
    border: 1px solid {t.accent_border};
    outline: none;
}}

QPushButton[role="nav"][active="true"] {{
    background-color: {t.accent_soft};
    border: 1px solid {t.accent_border};
    color: {t.text_primary};
    font-weight: 600;
}}

/* ==== Glassy Cards ==== */
QFrame[card="glass"] {{
    background-color: {t.bg_surface};
    border: 1px solid {t.border_default};
    border-radius: {RADIUS_MD}px;
}}

QFrame[card="hero"] {{
    background: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 1,
        stop: 0 {t.bg_surface_elevated},
        stop: 1 {t.bg_surface}
    );
    border: 1px solid {t.border_strong};
    border-radius: {RADIUS_LG}px;
}}

QFrame[card="stat"] {{
    background-color: {t.bg_surface};
    border: 1px solid {t.border_default};
    border-radius: {RADIUS_MD}px;
}}

QFrame[card="stat"]:hover {{
    background-color: {t.bg_surface_elevated};
    border: 1px solid {t.accent_border};
}}

QFrame[card="stat"]:focus {{
    border: 1px solid {t.accent};
    outline: none;
}}

QFrame[card="interactive"] {{
    background-color: {t.bg_surface};
    border: 1px solid {t.border_default};
    border-radius: {RADIUS_MD}px;
}}

QFrame[card="interactive"]:hover {{
    background-color: {t.bg_surface_elevated};
    border: 1px solid {t.accent_border};
}}

QFrame[card="toast"] {{
    background-color: {t.bg_surface_elevated};
    border: 1px solid {t.border_strong};
    border-radius: {RADIUS_MD}px;
}}

QFrame[card="floatingBar"] {{
    background-color: {t.bg_surface_elevated};
    border: 1px solid {t.accent_border};
    border-radius: {RADIUS_MD}px;
}}

/* ==== Status Pills ==== */
QLabel[pill="neutral"] {{
    background-color: {t.bg_subtle};
    border: 1px solid {t.border_subtle};
    border-radius: 10px;
    padding: 3px 10px;
    font-size: {FONT_SIZE_CAPTION}px;
    color: {t.text_secondary};
}}

QLabel[pill="accent"] {{
    background-color: {t.accent_soft};
    border: 1px solid {t.accent_border};
    border-radius: 10px;
    padding: 3px 10px;
    font-size: {FONT_SIZE_CAPTION}px;
    font-weight: 600;
    color: {t.text_primary};
}}

QLabel[pill="success"] {{
    background-color: {t.success_soft};
    border: 1px solid {t.success};
    border-radius: 10px;
    padding: 3px 10px;
    font-size: {FONT_SIZE_CAPTION}px;
    font-weight: 600;
    color: {t.success};
}}

QLabel[pill="warning"] {{
    background-color: {t.warning_soft};
    border: 1px solid {t.warning};
    border-radius: 10px;
    padding: 3px 10px;
    font-size: {FONT_SIZE_CAPTION}px;
    font-weight: 600;
    color: {t.warning};
}}

/* ==== Buttons ==== */
QPushButton, QToolButton {{
    background-color: {t.bg_surface};
    color: {t.text_primary};
    border: 1px solid {t.border_default};
    border-radius: {RADIUS_SM}px;
    padding: 6px 14px;
    font-weight: 500;
}}

QPushButton:hover, QToolButton:hover {{
    background-color: {t.bg_surface_elevated};
    border-color: {t.border_strong};
}}

QPushButton:pressed, QToolButton:pressed {{
    background-color: {t.bg_surface_pressed};
}}

QPushButton:focus, QToolButton:focus {{
    border: 1px solid {t.accent};
    outline: none;
}}

QPushButton:disabled, QToolButton:disabled {{
    background-color: {t.bg_subtle};
    color: {t.text_disabled};
    border-color: {t.border_subtle};
}}

QPushButton[variant="primary"] {{
    background: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 1,
        stop: 0 {t.accent},
        stop: 1 {t.accent_secondary}
    );
    color: {t.text_on_accent};
    border: 1px solid {t.accent_border};
    font-weight: 600;
    padding: 8px 18px;
}}

QPushButton[variant="primary"]:hover {{
    background-color: {t.accent_hover};
    border-color: {t.accent_hover};
}}

QPushButton[variant="primary"]:pressed {{
    background-color: {t.accent_pressed};
}}

QPushButton[variant="primary"]:focus {{
    border: 2px solid {t.text_on_accent};
}}

QPushButton[variant="primary"]:disabled {{
    background: {t.bg_subtle};
    color: {t.text_disabled};
    border-color: {t.border_subtle};
}}

QPushButton[variant="ghost"] {{
    background-color: transparent;
    border: 1px solid transparent;
    padding: 5px 10px;
    color: {t.text_secondary};
}}

QPushButton[variant="ghost"]:hover {{
    background-color: {t.bg_surface_hover};
    color: {t.text_primary};
}}

QPushButton[variant="ghost"]:pressed {{
    background-color: {t.bg_surface_pressed};
}}

QPushButton[variant="ghost"]:focus {{
    border: 1px solid {t.accent_border};
}}

QPushButton[variant="danger"] {{
    background-color: {t.danger_soft};
    color: {t.danger};
    border: 1px solid {t.danger};
    font-weight: 600;
}}

QPushButton[variant="danger"]:hover {{
    background-color: {t.danger};
    color: {t.text_on_accent};
}}

QPushButton[variant="icon"] {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: {RADIUS_SM}px;
    padding: 4px;
}}

QPushButton[variant="icon"]:hover {{
    background-color: {t.bg_surface_hover};
    border-color: {t.border_default};
}}

QPushButton[variant="icon"]:focus {{
    border-color: {t.accent};
}}

/* ==== Inputs & Combos ==== */
QLineEdit {{
    background-color: {t.bg_input};
    color: {t.text_primary};
    border: 1px solid {t.border_default};
    border-radius: {RADIUS_SM}px;
    padding: 6px 12px;
    selection-background-color: {t.accent};
    selection-color: {t.text_on_accent};
}}

QLineEdit:hover {{
    border-color: {t.border_strong};
}}

QLineEdit:focus {{
    border: 1px solid {t.accent};
}}

QLineEdit:disabled {{
    color: {t.text_disabled};
    background-color: {t.bg_subtle};
}}

QComboBox {{
    background-color: {t.bg_input};
    color: {t.text_primary};
    border: 1px solid {t.border_default};
    border-radius: {RADIUS_SM}px;
    padding: 6px 12px;
}}

QComboBox:hover {{
    border-color: {t.border_strong};
}}

QComboBox:focus {{
    border: 1px solid {t.accent};
}}

QComboBox:disabled {{
    color: {t.text_disabled};
    background-color: {t.bg_subtle};
}}

QComboBox::drop-down {{
    border: none;
    width: 24px;
}}

QComboBox QAbstractItemView {{
    background-color: {t.bg_tooltip};
    color: {t.text_primary};
    border: 1px solid {t.border_default};
    border-radius: {RADIUS_SM}px;
    padding: 4px;
    selection-background-color: {t.accent_soft};
    selection-color: {t.text_primary};
}}

/* ==== Checkboxes & Radios ==== */
QCheckBox, QRadioButton {{
    spacing: 8px;
    color: {t.text_primary};
}}

QCheckBox:disabled, QRadioButton:disabled {{
    color: {t.text_disabled};
}}

QCheckBox::indicator, QRadioButton::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid {t.border_strong};
    background-color: {t.bg_input};
}}

QCheckBox::indicator {{
    border-radius: 4px;
}}

QRadioButton::indicator {{
    border-radius: 9px;
}}

QCheckBox::indicator:checked, QRadioButton::indicator:checked {{
    background-color: {t.accent};
    border-color: {t.accent};
}}

QCheckBox::indicator:hover, QRadioButton::indicator:hover {{
    border-color: {t.accent_hover};
}}

/* ==== Progress Bar (thin, modern) ==== */
QProgressBar {{
    background-color: {t.bg_subtle};
    border: none;
    border-radius: 4px;
    min-height: 7px;
    max-height: 7px;
    text-align: center;
    color: transparent;
}}

QProgressBar::chunk {{
    background: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0 {t.accent},
        stop: 1 {t.accent_secondary}
    );
    border-radius: 4px;
}}

/* ==== List Views (Photo Grid & Picker Lists) ==== */
QListView, QListWidget {{
    background-color: transparent;
    border: none;
    outline: none;
}}

QListWidget[card="list"] {{
    background-color: {t.bg_surface};
    border: 1px solid {t.border_default};
    border-radius: {RADIUS_SM}px;
    padding: 4px;
}}

QListWidget[card="list"]::item {{
    padding: 8px;
    border-radius: 6px;
}}

QListWidget[card="list"]::item:hover {{
    background-color: {t.bg_surface_hover};
}}

QListWidget[card="list"]::item:selected {{
    background-color: {t.accent_soft};
    color: {t.text_primary};
}}

/* ==== Context Menus & Tooltips ==== */
QMenu {{
    background-color: {t.bg_tooltip};
    color: {t.text_primary};
    border: 1px solid {t.border_default};
    border-radius: {RADIUS_SM}px;
    padding: 6px;
}}

QMenu::item {{
    padding: 7px 20px;
    border-radius: 6px;
}}

QMenu::item:selected {{
    background-color: {t.accent_soft};
    color: {t.text_primary};
}}

QMenu::separator {{
    height: 1px;
    background-color: {t.border_subtle};
    margin: 4px 8px;
}}

QToolTip {{
    background-color: {t.bg_tooltip};
    color: {t.text_primary};
    border: 1px solid {t.border_default};
    border-radius: 6px;
    padding: 5px 8px;
    font-size: {FONT_SIZE_CAPTION}px;
}}

/* ==== Scrollbars ==== */
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 2px;
}}

QScrollBar::handle:vertical {{
    background-color: {t.scrollbar_handle};
    border-radius: 4px;
    min-height: 28px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: {t.scrollbar_handle_hover};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0px;
}}

QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 2px;
}}

QScrollBar::handle:horizontal {{
    background-color: {t.scrollbar_handle};
    border-radius: 4px;
    min-width: 28px;
}}

QScrollBar::handle:horizontal:hover {{
    background-color: {t.scrollbar_handle_hover};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
    width: 0px;
}}
"""


# ---------------------------------------------------------------------------
# System Theme Detection + Windows 11 DWM Hook (with safe fallback)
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
    """
    Optionally apply Windows 10/11 dark titlebar and Windows 11 Mica backdrop.

    Safe no-op on non-Windows platforms, offscreen QPA, or older Windows builds.
    """
    if sys.platform != "win32":
        return
    try:
        hwnd = int(widget.winId())
        if not hwnd:
            return
        dwmapi = ctypes.windll.dwmapi
        dark_val = ctypes.c_int(1 if is_dark else 0)
        # DWMWA_USE_IMMERSIVE_DARK_MODE (20 on Win10 20H1+/Win11, 19 on older Win10)
        hr = dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark_val), ctypes.sizeof(dark_val))
        if hr != 0:
            dwmapi.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(dark_val), ctypes.sizeof(dark_val))

        # Windows 11 22H2+ (build >= 22621): request subtle Mica system backdrop if available
        ver = sys.getwindowsversion()
        if ver.build >= 22621:
            backdrop = ctypes.c_int(2)  # DWMSBT_MAINWINDOW (Mica)
            dwmapi.DwmSetWindowAttribute(hwnd, 38, ctypes.byref(backdrop), ctypes.sizeof(backdrop))
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Runtime Theme Manager (persisted via QSettings)
# ---------------------------------------------------------------------------

class ThemeManager(QObject):
    """Singleton-style theme controller supporting Light, Dark, and Follow system."""

    theme_changed = Signal(object)  # emits ThemeTokens

    PREF_SYSTEM = "system"
    PREF_LIGHT = "light"
    PREF_DARK = "dark"

    def __init__(self) -> None:
        super().__init__()
        self._preference = self._load_preference()
        self._tokens = self._resolve_tokens(self._preference)
        self._hooked_system = False

    def _settings(self) -> QSettings:
        return QSettings("AutoSorter", "Auto-Sorter")

    def _load_preference(self) -> str:
        val = str(self._settings().value("ui/theme", self.PREF_SYSTEM) or self.PREF_SYSTEM).lower()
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
        """Persist theme preference ('system' | 'light' | 'dark') and apply instantly."""
        if pref not in (self.PREF_SYSTEM, self.PREF_LIGHT, self.PREF_DARK):
            pref = self.PREF_SYSTEM
        self._preference = pref
        self._settings().setValue("ui/theme", pref)
        self.apply_to_app()

    def apply_to_app(self, app: Optional[QApplication] = None) -> ThemeTokens:
        """Generate QSS & QPalette for the active theme and apply immediately."""
        app = app or QApplication.instance()
        self._tokens = self._resolve_tokens(self._preference)
        t = self._tokens

        if app is not None:
            if not self._hooked_system:
                self._hooked_system = True
                try:
                    app.styleHints().colorSchemeChanged.connect(self._on_system_scheme_changed)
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
            pal.setColor(QPalette.ColorRole.Window, QColor(t.bg_window_top))
            pal.setColor(QPalette.ColorRole.WindowText, QColor(t.text_primary))
            pal.setColor(QPalette.ColorRole.Base, QColor(t.bg_window_bottom))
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
    """Return the process-wide ThemeManager instance."""
    global _theme_manager
    if _theme_manager is None:
        _theme_manager = ThemeManager()
    return _theme_manager


# ---------------------------------------------------------------------------
# Legacy constants kept for transitional compatibility
# ---------------------------------------------------------------------------

STYLE_MUTED_LABEL = "color: #8792A8;"
STYLE_HINT_LABEL = "font-size: 13px; color: #8792A8;"
STYLE_STATUS_BAR = "color: #8792A8; padding-top: 4px;"
STYLE_CARD_ICON_BTN = "border: none; font-size: 14px; padding: 0;"
STYLE_SECTION_TITLE = "font-size: 15px; font-weight: 600;"
STYLE_PERSON_COUNT = "font-size: 12px; color: #8792A8;"
STYLE_SMALL_BTN = "font-size: 12px; padding: 3px 10px;"
