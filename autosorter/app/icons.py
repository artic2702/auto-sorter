"""
Monochrome outline SVG icon renderer & cache for Auto-Sorter.

Uses a single uniform 1.6px-stroke outline icon set (16-18 px) rendered in the
active theme's text color and cached by (name, size, color).
"""

from __future__ import annotations

from typing import Dict, Tuple

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer


_SVG_PATHS: Dict[str, str] = {
    "home": (
        '<path d="M3 10.5L12 3l9 7.5V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/>'
    ),
    "photos": (
        '<rect x="3" y="4" width="18" height="16" rx="2"/>'
        '<circle cx="8.5" cy="9.5" r="1.5"/>'
        '<path d="M21 15l-5-5L5 20"/>'
    ),
    "people": (
        '<circle cx="9" cy="7.5" r="3.5"/>'
        '<path d="M2.5 19.5c0-3.3 2.9-5.5 6.5-5.5s6.5 2.2 6.5 5.5"/>'
        '<circle cx="17.5" cy="8.5" r="2.5"/>'
        '<path d="M16.5 14.5c2.7.3 5 2.1 5 5"/>'
    ),
    "person": (
        '<circle cx="12" cy="8" r="4"/>'
        '<path d="M4.5 20c0-3.8 3.4-6 7.5-6s7.5 2.2 7.5 6"/>'
    ),
    "albums": (
        '<rect x="3" y="6" width="14" height="14" rx="2"/>'
        '<path d="M7 3h12a2 2 0 0 1 2 2v12"/>'
        '<circle cx="8" cy="11" r="1.3"/>'
        '<path d="M17 16l-3.5-3.5L7 19"/>'
    ),
    "similar": (
        '<circle cx="10.5" cy="10.5" r="6"/>'
        '<path d="M20 20l-4.5-4.5"/>'
    ),
    "favorites": (
        '<path d="M12 20.5l-7.2-6.8A4.6 4.6 0 0 1 11.4 7L12 7.7l.6-.7a4.6 4.6 0 0 1 6.6 6.7z"/>'
    ),
    "favorites_filled": (
        '<path fill="currentColor" d="M12 20.5l-7.2-6.8A4.6 4.6 0 0 1 11.4 7L12 7.7l.6-.7a4.6 4.6 0 0 1 6.6 6.7z"/>'
    ),
    "export": (
        '<path d="M12 15V4"/>'
        '<path d="M7.5 8.5L12 4l4.5 4.5"/>'
        '<path d="M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>'
    ),
    "settings": (
        '<circle cx="12" cy="12" r="3"/>'
        '<path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06'
        'a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09'
        'a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06'
        'a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09'
        'a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06'
        'a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09'
        'a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06'
        'a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09'
        'a1.65 1.65 0 0 0-1.51 1z"/>'
    ),
    "search": (
        '<circle cx="11" cy="11" r="6.5"/>'
        '<path d="M20 20l-4.2-4.2"/>'
    ),
    "folder": (
        '<path d="M3 6a2 2 0 0 1 2-2h4.5l2 2H19a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'
    ),
    "sidebar": (
        '<rect x="3" y="4" width="18" height="16" rx="2"/>'
        '<path d="M9 4v16"/>'
    ),
    "edit": (
        '<path d="M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z"/>'
    ),
    "merge": (
        '<circle cx="6" cy="6" r="2.5"/>'
        '<circle cx="18" cy="6" r="2.5"/>'
        '<circle cx="12" cy="18" r="2.5"/>'
        '<path d="M6 8.5v2a3 3 0 0 0 3 3h6a3 3 0 0 0 3-3v-2"/>'
        '<path d="M12 13.5v2"/>'
    ),
    "eye": (
        '<path d="M2 12s3.5-6 10-6 10 6 10 6-3.5 6-10 6-10-6-10-6z"/>'
        '<circle cx="12" cy="12" r="2.5"/>'
    ),
    "eye_off": (
        '<path d="M3 3l18 18"/>'
        '<path d="M10.6 10.6a2.5 2.5 0 0 0 3.4 3.4"/>'
        '<path d="M9.9 5.2A10.6 10.6 0 0 1 12 5c6.5 0 10 7 10 7a17.6 17.6 0 0 1-4.1 4.8"/>'
        '<path d="M6.2 6.2A17.7 17.7 0 0 0 2 12s3.5 7 10 7a9.9 9.9 0 0 0 4.8-1.2"/>'
    ),
    "trash": (
        '<path d="M4 6h16"/>'
        '<path d="M9 6V4h6v2"/>'
        '<path d="M6 6l1 14a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1l1-14"/>'
    ),
    "plus": (
        '<path d="M12 5v14M5 12h14"/>'
    ),
    "check": (
        '<path d="M5 12.5l4.5 4.5L19 7.5"/>'
    ),
    "close": (
        '<path d="M6 6l12 12M18 6L6 18"/>'
    ),
    "chevron_left": (
        '<path d="M15 6l-6 6 6 6"/>'
    ),
    "chevron_right": (
        '<path d="M9 6l6 6-6 6"/>'
    ),
    "chevron_down": (
        '<path d="M6 9l6 6 6-6"/>'
    ),
    "zoom_in": (
        '<circle cx="11" cy="11" r="6.5"/>'
        '<path d="M20 20l-4.2-4.2M11 8v6M8 11h6"/>'
    ),
    "zoom_out": (
        '<circle cx="11" cy="11" r="6.5"/>'
        '<path d="M20 20l-4.2-4.2M8 11h6"/>'
    ),
    "info": (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M12 16v-4M12 8h.01"/>'
    ),
    "tag": (
        '<path d="M20 12.6L12.6 20a2 2 0 0 1-2.8 0L4 14.2V4h10.2l5.8 5.8a2 2 0 0 1 0 2.8z"/>'
        '<circle cx="8.5" cy="8.5" r="1.2"/>'
    ),
    "doc": (
        '<path d="M6 3h8l4 4v14H6z"/>'
        '<path d="M14 3v4h4M9 12h6M9 16h4"/>'
    ),
}


_PIXMAP_CACHE: Dict[Tuple[str, int, str], QPixmap] = {}
_ICON_CACHE: Dict[Tuple[str, int, str], QIcon] = {}


def get_icon_pixmap(name: str, size: int = 16, color: str = "#f3f3f4") -> QPixmap:
    """Render (or return cached) an outline SVG icon as a QPixmap."""
    key = (name, size, color)
    cached = _PIXMAP_CACHE.get(key)
    if cached is not None and not cached.isNull():
        return cached

    body = _SVG_PATHS.get(name, _SVG_PATHS["info"])
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.65" '
        f'stroke-linecap="round" stroke-linejoin="round" color="{color}">'
        f"{body}</svg>"
    )

    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter, QRectF(0, 0, size, size))
    painter.end()

    _PIXMAP_CACHE[key] = pm
    return pm


def get_icon(name: str, size: int = 16, color: str = "#f3f3f4") -> QIcon:
    """Return a cached QIcon for the given icon name, size, and hex color."""
    key = (name, size, color)
    cached = _ICON_CACHE.get(key)
    if cached is not None:
        return cached
    icon = QIcon(get_icon_pixmap(name, size=size, color=color))
    _ICON_CACHE[key] = icon
    return icon


def clear_icon_cache() -> None:
    _PIXMAP_CACHE.clear()
    _ICON_CACHE.clear()
