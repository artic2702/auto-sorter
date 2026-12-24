"""
Dark immersive Photo Viewer for Auto-Sorter.

Features:
- Dark neutral canvas (#111113) with quiet top toolbar
- Arrow-key navigation (Left / Right) across the current photo list
- Zoom in / out / Fit + mouse wheel zoom
- Face tags overlay toggle with click-to-assign/move/unassign/similar menu
- Favorite heart button
- Toggleable Info drawer (file details, dimensions, date, people)
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from autosorter.core.collections_store import CollectionsStore
from autosorter.app.icons import get_icon
from autosorter.app.widgets import ElidedLabel, person_label_map
from autosorter.core.thumbnailer import _read_image_safe


# Photos are decoded here so that the window never waits for one. The second thread is for when the
# user moves on while a photo that is no longer needed is still being decoded.
_DECODERS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="viewer")
_THUMB_KEYS = ("thumb_path", "width", "height")


def _decode_photo(path: str) -> Optional[QImage]:
    img = _read_image_safe(path)
    if img is None:
        return None
    h, w = img.shape[:2]
    # Converting (which also copies) here saves the UI thread from doing it in QPixmap.fromImage
    return QImage(img.data, w, h, 3 * w, QImage.Format.Format_BGR888).convertToFormat(
        QImage.Format.Format_RGB32
    )


class _ViewerCanvas(QLabel):
    """Displays scaled photo + optional interactive face bounding boxes + drag pan."""

    face_clicked = Signal(dict, QPoint)
    zoom_wheel = Signal(int)
    pan_delta = Signal(int, int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._face_rects: List[Tuple[QRect, dict]] = []
        self._can_pan: bool = False
        self._dragging: bool = False
        self._press_pos: Optional[QPoint] = None
        self._last_drag_pos: Optional[QPoint] = None
        self._pressed_face: Optional[dict] = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setStyleSheet("background-color: #111113; color: #a8a8b0;")

    def set_face_rects(self, rects: List[Tuple[QRect, dict]]) -> None:
        self._face_rects = rects
        self._update_cursor()

    def set_pan_enabled(self, enabled: bool) -> None:
        self._can_pan = enabled
        self._update_cursor()

    def _update_cursor(self, pos: Optional[QPoint] = None) -> None:
        if self._dragging:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if pos is not None and self._hit_face(pos) is not None:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            return
        if self._can_pan:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif self._face_rects:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def _hit_face(self, pos: QPoint) -> Optional[dict]:
        if not self._face_rects:
            return None
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return None
        ox = (self.width() - pm.width()) // 2
        oy = (self.height() - pm.height()) // 2
        ax = pos.x() - ox
        ay = pos.y() - oy
        for rect, face_row in self._face_rects:
            if rect.contains(ax, ay):
                return face_row
        return None

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            gpos = event.globalPosition().toPoint()
            self._press_pos = gpos
            self._last_drag_pos = gpos
            self._dragging = False
            self._pressed_face = self._hit_face(event.position().toPoint())
            if self._can_pan or self._pressed_face is not None:
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (event.buttons() & Qt.MouseButton.LeftButton) and self._press_pos is not None:
            cur = event.globalPosition().toPoint()
            if not self._dragging and self._can_pan and (cur - self._press_pos).manhattanLength() >= 4:
                self._dragging = True
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            if self._dragging and self._last_drag_pos is not None:
                delta = cur - self._last_drag_pos
                self._last_drag_pos = cur
                self.pan_delta.emit(-delta.x(), -delta.y())
                event.accept()
                return
        self._update_cursor(event.position().toPoint())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            was_dragging = self._dragging
            pressed_face = self._pressed_face
            self._dragging = False
            self._press_pos = None
            self._last_drag_pos = None
            self._pressed_face = None
            self._update_cursor(event.position().toPoint())
            if not was_dragging and pressed_face is not None:
                self.face_clicked.emit(pressed_face, event.globalPosition().toPoint())
                event.accept()
                return
            if was_dragging:
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            self.zoom_wheel.emit(1 if delta > 0 else -1)
            event.accept()
            return
        super().wheelEvent(event)


class _ViewerScrollArea(QScrollArea):
    viewport_resized = Signal()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.viewport_resized.emit()


class PhotoViewer(QWidget):
    """Dark immersive photo viewer with arrow navigation, zoom, info drawer, and face tags."""

    changed = Signal()
    closed = Signal()  # emitted after the window has been closed (owners drop their reference)

    def __init__(
        self,
        image_path: str,
        faces: list,
        data_folder: Optional[Path] = None,
        parent: Optional[QWidget] = None,
        image_list: Optional[List[Any]] = None,
        collections_store: Optional[CollectionsStore] = None,
        on_favorite_changed: Optional[Callable[[], None]] = None,
        on_person_clicked: Optional[Callable[[int], None]] = None,
    ) -> None:
        super().__init__(parent)
        self._data_folder = data_folder
        self._collections = collections_store or (
            CollectionsStore(data_folder) if data_folder else None
        )
        self._on_favorite_changed = on_favorite_changed
        self._on_person_clicked = on_person_clicked
        self._similar_panels: list = []

        self._image_list: List[Any] = list(image_list or [])
        self._current_index: int = self._find_index(image_path)
        self._image_path: str = image_path
        self._faces: list = [f for f in faces if f["det_score"] >= 0]

        self._raw_pixmap: Optional[QPixmap] = None  # the photo, or its thumbnail while loading
        self._image_size = QSize()  # of the photo itself, also while the thumbnail is shown
        self._direction = 1  # last navigation step: +1 or -1
        self._decoding: Dict[str, Future] = {}
        # Polled instead of signalled: worker threads must never hold a reference to a widget
        self._decode_timer = QTimer(self)
        self._decode_timer.setInterval(10)
        self._decode_timer.timeout.connect(self._check_decoded)
        self._zoom_mode: str = "fit"  # "fit" or "custom"
        self._zoom_factor: float = 1.0
        self._show_face_tags: bool = True
        self._show_info: bool = False

        self.setWindowTitle(Path(image_path).name)
        self.resize(1040, 760)
        self.setMinimumSize(640, 440)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet("PhotoViewer { background-color: #111113; color: #f3f3f4; }")

        self._build_ui()
        self._load_current_image()

    def _find_index(self, image_path: str) -> int:
        norm = str(Path(image_path))
        for i, row in enumerate(self._image_list):
            if str(Path(row["path"])) == norm:
                return i
        return -1

    # ==================================================================
    # UI Construction
    # ==================================================================

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top toolbar (scoped ID avoids QLabel inheriting QFrame bottom border)
        toolbar = QFrame()
        toolbar.setObjectName("ViewerToolbar")
        toolbar.setFixedHeight(48)
        toolbar.setStyleSheet(
            "#ViewerToolbar { background-color: #18181b; border-bottom: 1px solid rgba(255,255,255,0.08); }"
            "#ViewerToolbar QLabel { background: transparent; border: none; }"
            "#ViewerToolbar QPushButton { background: transparent; border: none; border-radius: 6px; "
            "color: #f3f3f4; padding: 5px 8px; font-size: 12px; }"
            "#ViewerToolbar QPushButton:hover { background-color: rgba(255,255,255,0.08); }"
            "#ViewerToolbar QPushButton:checked { background-color: rgba(59,130,246,0.22); color: #ffffff; }"
            "#ViewerToolbar QPushButton:disabled { color: #5e5e66; }"
        )
        tb = QHBoxLayout(toolbar)
        tb.setContentsMargins(14, 6, 14, 6)
        tb.setSpacing(6)

        self._title_lbl = ElidedLabel(Path(self._image_path).name, Qt.TextElideMode.ElideMiddle)
        self._title_lbl.setSizePolicy(
            self._title_lbl.sizePolicy().Policy.Maximum,
            self._title_lbl.sizePolicy().Policy.Preferred,
        )
        self._title_lbl.setStyleSheet("font-size: 13px; font-weight: 600; color: #f3f3f4;")
        tb.addWidget(self._title_lbl)

        self._pos_lbl = QLabel("")
        self._pos_lbl.setStyleSheet("font-size: 12px; color: #a8a8b0; padding-left: 4px;")
        tb.addWidget(self._pos_lbl)

        tb.addStretch(1)

        # Navigation arrows
        self._prev_btn = QPushButton()
        self._prev_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._prev_btn.setIcon(get_icon("chevron_left", 16, "#f3f3f4"))
        self._prev_btn.setToolTip("Previous photo (Left arrow)")
        self._prev_btn.clicked.connect(lambda: self._step(-1))
        tb.addWidget(self._prev_btn)

        self._next_btn = QPushButton()
        self._next_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._next_btn.setIcon(get_icon("chevron_right", 16, "#f3f3f4"))
        self._next_btn.setToolTip("Next photo (Right arrow)")
        self._next_btn.clicked.connect(lambda: self._step(1))
        tb.addWidget(self._next_btn)

        # Zoom controls (live percentage + Fit toggle)
        self._zoom_out_btn = QPushButton()
        self._zoom_out_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._zoom_out_btn.setIcon(get_icon("zoom_out", 16, "#f3f3f4"))
        self._zoom_out_btn.setToolTip("Zoom out (-)")
        self._zoom_out_btn.clicked.connect(lambda: self._adjust_zoom(0.8))
        tb.addWidget(self._zoom_out_btn)

        self._zoom_lbl = QLabel("100%")
        self._zoom_lbl.setMinimumWidth(42)
        self._zoom_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._zoom_lbl.setStyleSheet("font-size: 12px; color: #a8a8b0;")
        self._zoom_lbl.setToolTip("Current zoom level")
        tb.addWidget(self._zoom_lbl)

        self._fit_btn = QPushButton("Fit")
        self._fit_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._fit_btn.setCheckable(True)
        self._fit_btn.setChecked(True)
        self._fit_btn.setToolTip("Fit photo to window (0)")
        self._fit_btn.clicked.connect(self._reset_zoom_fit)
        tb.addWidget(self._fit_btn)

        self._zoom_in_btn = QPushButton()
        self._zoom_in_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._zoom_in_btn.setIcon(get_icon("zoom_in", 16, "#f3f3f4"))
        self._zoom_in_btn.setToolTip("Zoom in (+)")
        self._zoom_in_btn.clicked.connect(lambda: self._adjust_zoom(1.25))
        tb.addWidget(self._zoom_in_btn)

        # Face tags toggle
        self._tags_btn = QPushButton("Face tags")
        self._tags_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._tags_btn.setIcon(get_icon("tag", 15, "#f3f3f4"))
        self._tags_btn.setCheckable(True)
        self._tags_btn.setChecked(True)
        self._tags_btn.setToolTip("Toggle face tags overlay (T)")
        self._tags_btn.toggled.connect(self._toggle_face_tags)
        tb.addWidget(self._tags_btn)

        # Favorite button
        self._fav_btn = QPushButton()
        self._fav_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._fav_btn.setToolTip("Add to favorites (F)")
        self._fav_btn.clicked.connect(self._toggle_favorite)
        tb.addWidget(self._fav_btn)

        # Info drawer toggle
        self._info_btn = QPushButton()
        self._info_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._info_btn.setIcon(get_icon("info", 16, "#f3f3f4"))
        self._info_btn.setCheckable(True)
        self._info_btn.setToolTip("Photo details (I)")
        self._info_btn.toggled.connect(self._toggle_info_drawer)
        tb.addWidget(self._info_btn)

        # Close
        close_btn = QPushButton()
        close_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        close_btn.setIcon(get_icon("close", 16, "#f3f3f4"))
        close_btn.setToolTip("Close viewer (Esc)")
        close_btn.clicked.connect(self.close)
        tb.addWidget(close_btn)

        root.addWidget(toolbar)

        # Main split: Canvas + Info Drawer
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        self._scroll = _ViewerScrollArea()
        self._scroll.viewport_resized.connect(self._on_viewport_resized)
        self._scroll.setWidgetResizable(False)
        self._scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._scroll.setStyleSheet(
            "QScrollArea { background-color: #111113; border: none; }"
            "QScrollBar:horizontal { background: #18181b; height: 10px; margin: 0; }"
            "QScrollBar::handle:horizontal { background: rgba(255,255,255,0.28); border-radius: 5px; min-width: 28px; }"
            "QScrollBar::handle:horizontal:hover { background: rgba(255,255,255,0.45); }"
            "QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal, QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: none; width: 0px; }"
            "QScrollBar:vertical { background: #18181b; width: 10px; margin: 0; }"
            "QScrollBar::handle:vertical { background: rgba(255,255,255,0.28); border-radius: 5px; min-height: 28px; }"
            "QScrollBar::handle:vertical:hover { background: rgba(255,255,255,0.45); }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical, QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; height: 0px; }"
        )

        self._canvas = _ViewerCanvas()
        self._canvas.face_clicked.connect(self._on_face_clicked)
        self._canvas.zoom_wheel.connect(self._on_wheel_zoom)
        self._canvas.pan_delta.connect(self._pan_by)
        self._scroll.setWidget(self._canvas)
        body.addWidget(self._scroll, stretch=1)

        # Info drawer
        self._info_drawer = QFrame()
        self._info_drawer.setObjectName("ViewerInfoDrawer")
        self._info_drawer.setFixedWidth(268)
        self._info_drawer.setStyleSheet(
            "#ViewerInfoDrawer { background-color: #18181b; border-left: 1px solid rgba(255,255,255,0.08); }"
            "#ViewerInfoDrawer QLabel { color: #f3f3f4; background: transparent; border: none; }"
            "#ViewerInfoDrawer QPushButton { background: transparent; border: none; border-radius: 4px; "
            "color: #60a5fa; text-align: left; padding: 3px 6px 3px 0px; font-size: 12px; }"
            "#ViewerInfoDrawer QPushButton:hover { background-color: rgba(255,255,255,0.08); color: #93c5fd; }"
        )
        drawer_layout = QVBoxLayout(self._info_drawer)
        drawer_layout.setContentsMargins(18, 18, 18, 18)
        drawer_layout.setSpacing(14)

        drawer_title = QLabel("Details")
        drawer_title.setStyleSheet("font-size: 13px; font-weight: 600;")
        drawer_layout.addWidget(drawer_title)

        self._info_details_box = QWidget()
        self._info_details_lay = QVBoxLayout(self._info_details_box)
        self._info_details_lay.setContentsMargins(0, 0, 0, 0)
        self._info_details_lay.setSpacing(8)
        drawer_layout.addWidget(self._info_details_box)

        # Keep compatibility label summarizing details
        self._info_details_lbl = QLabel("")
        self._info_details_lbl.setVisible(False)
        drawer_layout.addWidget(self._info_details_lbl)

        drawer_layout.addSpacing(4)
        self._people_hdr = QLabel("People in photo")
        self._people_hdr.setContentsMargins(0, 0, 0, 0)
        self._people_hdr.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._people_hdr.setStyleSheet("font-size: 12px; font-weight: 600; color: #f3f3f4;")
        drawer_layout.addWidget(self._people_hdr)

        self._info_people_box = QWidget()
        self._info_people_lay = QVBoxLayout(self._info_people_box)
        self._info_people_lay.setContentsMargins(0, 0, 0, 0)
        self._info_people_lay.setSpacing(4)
        drawer_layout.addWidget(self._info_people_box)

        self._info_people_lbl = QLabel("")
        self._info_people_lbl.setWordWrap(True)
        self._info_people_lbl.setStyleSheet("font-size: 12px; color: #a8a8b0;")
        drawer_layout.addWidget(self._info_people_lbl)

        drawer_layout.addStretch(1)
        self._info_drawer.setVisible(False)
        body.addWidget(self._info_drawer)

        root.addLayout(body, stretch=1)

    # ==================================================================
    # Image Loading, Zoom & Navigation
    # ==================================================================

    def _current_image_row(self) -> Any:
        if 0 <= self._current_index < len(self._image_list):
            return self._image_list[self._current_index]
        if self._data_folder and (self._data_folder / "library.db").is_file():
            from autosorter.core.db import Database

            with Database(self._data_folder / "library.db") as db:
                return db.get_image_by_path(self._image_path)
        return {"path": self._image_path, "sha256": None}

    def _load_current_image(self) -> None:
        self._title_lbl.setText(Path(self._image_path).name)
        self.setWindowTitle(Path(self._image_path).name)

        if 0 <= self._current_index < len(self._image_list) and len(self._image_list) > 0:
            self._pos_lbl.setText(f"{self._current_index + 1} of {len(self._image_list)}")
            self._pos_lbl.setVisible(True)
        else:
            self._pos_lbl.setVisible(False)

        has_nav = len(self._image_list) > 1
        self._prev_btn.setVisible(has_nav)
        self._next_btn.setVisible(has_nav)
        self._prev_btn.setEnabled(self._current_index > 0)
        self._next_btn.setEnabled(0 <= self._current_index < len(self._image_list) - 1)

        self._update_favorite_icon()

        self._show_thumbnail()
        self._forget_decoded(keep=self._image_path)  # e.g. photos skipped by holding an arrow key
        self._start_decoding(self._image_path)
        self._decode_timer.start()

    def _show_thumbnail(self) -> None:
        """Show the enlarged thumbnail until the photo itself has been decoded."""
        row = self._current_image_row()
        known = {k: row[k] for k in ("thumb_path", "width", "height") if k in row.keys()} if row else {}
        thumb = QPixmap(known["thumb_path"]) if all(known.get(k) for k in _THUMB_KEYS) else QPixmap()
        if thumb.isNull():
            self._show_message("Loading...")
        else:
            self._raw_pixmap = thumb
            self._image_size = QSize(known["width"], known["height"])
            self._render_pixmap()
        self._update_info_drawer()

    def _show_message(self, text: str) -> None:
        self._raw_pixmap = None
        self._canvas.set_face_rects([])
        self._canvas.set_pan_enabled(False)
        vp = self._scroll.viewport().size()
        self._canvas.setFixedSize(max(200, vp.width()), max(200, vp.height()))
        self._canvas.setText(text)

    def _start_decoding(self, path: str) -> None:
        if path not in self._decoding:
            self._decoding[path] = _DECODERS.submit(_decode_photo, path)

    def _check_decoded(self) -> None:
        future = self._decoding.get(self._image_path)
        if future is None or not future.done():
            return
        self._decode_timer.stop()
        image = None if future.exception() else future.result()
        if image is None:
            self._show_message("Could not load image")
        else:
            self._raw_pixmap = QPixmap.fromImage(image)
            self._image_size = image.size()
            self._render_pixmap()
        self._update_info_drawer()

        # Have the photo that probably comes next ready. Only that one: each takes about 100 MB.
        upcoming = self._current_index + self._direction
        keep = None
        if self._current_index >= 0 and 0 <= upcoming < len(self._image_list):
            keep = self._image_list[upcoming]["path"]
        self._forget_decoded(keep)
        if keep is not None:
            self._start_decoding(keep)

    def _forget_decoded(self, keep: Optional[str] = None) -> None:
        for path in [p for p in self._decoding if p != keep]:
            self._decoding.pop(path).cancel()

    def _refresh_faces_and_names(self) -> Tuple[list, dict]:
        names: dict = {}
        if self._data_folder and (self._data_folder / "library.db").is_file():
            from autosorter.core.db import Database

            with Database(self._data_folder / "library.db") as db:
                if 0 <= self._current_index < len(self._image_list):
                    img_id = self._image_list[self._current_index]["id"]
                    self._faces = [f for f in db.get_faces_for_image(img_id) if f["det_score"] >= 0]
                else:
                    fresh = []
                    for f in self._faces:
                        ref = db.get_face_by_id(f["id"])
                        if ref is not None and ref["det_score"] >= 0:
                            fresh.append(ref)
                    self._faces = fresh
                all_names = person_label_map(db.get_all_persons())
                for f in self._faces:
                    pid = f["person_id"]
                    if pid and pid in all_names:
                        names[pid] = all_names[pid]
        return self._faces, names

    def _render_pixmap(self) -> None:
        if self._raw_pixmap is None or self._raw_pixmap.isNull():
            return

        vp = self._scroll.viewport().size()
        avail_w = max(200, vp.width() - 16)
        avail_h = max(200, vp.height() - 16)

        hbar = self._scroll.horizontalScrollBar()
        vbar = self._scroll.verticalScrollBar()
        old_w = max(1, self._canvas.width())
        old_h = max(1, self._canvas.height())
        if self._zoom_mode == "custom" and (hbar.maximum() > 0 or vbar.maximum() > 0):
            rx = (hbar.value() + vp.width() / 2.0) / old_w
            ry = (vbar.value() + vp.height() / 2.0) / old_h
        else:
            rx, ry = 0.5, 0.5

        if self._zoom_mode == "fit":
            display = self._raw_pixmap.scaled(
                avail_w,
                avail_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._zoom_factor = display.width() / max(1, self._image_size.width())
            self._fit_btn.setChecked(True)
        else:
            target_w = max(40, int(round(self._image_size.width() * self._zoom_factor)))
            target_h = max(40, int(round(self._image_size.height() * self._zoom_factor)))
            display = self._raw_pixmap.scaled(
                target_w,
                target_h,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._fit_btn.setChecked(False)
        self._zoom_lbl.setText(f"{int(round(self._zoom_factor * 100))}%")

        faces, names = self._refresh_faces_and_names()
        face_rects: List[Tuple[QRect, dict]] = []

        if self._show_face_tags and faces:
            sx = display.width() / max(1, self._image_size.width())
            sy = display.height() / max(1, self._image_size.height())
            painter = QPainter(display)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            fm = painter.fontMetrics()

            for face in faces:
                x = int(face["bbox_x"] * sx)
                y = int(face["bbox_y"] * sy)
                w = int(face["bbox_w"] * sx)
                h = int(face["bbox_h"] * sy)
                rect = QRect(x, y, w, h)
                face_rects.append((rect, face))

                pen = QPen(QColor("#3b82f6"), 2)
                painter.setPen(pen)
                painter.drawRoundedRect(rect, 4, 4)

                tag = names.get(face["person_id"]) or "Unknown"
                tw = fm.horizontalAdvance(tag) + 12
                th = fm.height() + 4
                ty = y - th - 4 if y > th + 6 else y + h + 4
                pill_rect = QRect(x, ty, tw, th)
                p = QPainterPath()
                p.addRoundedRect(pill_rect, 4, 4)
                painter.fillPath(p, QColor(24, 24, 27, 210))
                painter.setPen(QColor("#f3f3f4"))
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, tag)

            painter.end()

        canvas_w = max(max(1, vp.width()), display.width())
        canvas_h = max(max(1, vp.height()), display.height())
        self._canvas.setFixedSize(canvas_w, canvas_h)
        self._canvas.set_face_rects(face_rects)
        self._canvas.set_pan_enabled(
            display.width() > vp.width() or display.height() > vp.height()
        )
        self._canvas.setPixmap(display)

        if self._zoom_mode == "fit":
            hbar.setValue(0)
            vbar.setValue(0)
        else:
            hbar.setValue(max(0, min(hbar.maximum(), int(round(rx * canvas_w - vp.width() / 2.0)))))
            vbar.setValue(max(0, min(vbar.maximum(), int(round(ry * canvas_h - vp.height() / 2.0)))))

    def _pan_by(self, dx: int, dy: int) -> None:
        hbar = self._scroll.horizontalScrollBar()
        vbar = self._scroll.verticalScrollBar()
        if hbar.maximum() > 0:
            hbar.setValue(max(0, min(hbar.maximum(), hbar.value() + dx)))
        if vbar.maximum() > 0:
            vbar.setValue(max(0, min(vbar.maximum(), vbar.value() + dy)))

    def _step(self, delta: int) -> None:
        if not self._image_list:
            return
        nxt = self._current_index + delta
        if 0 <= nxt < len(self._image_list):
            self._current_index = nxt
            self._direction = delta
            self._image_path = self._image_list[nxt]["path"]
            self._zoom_mode = "fit"
            self._load_current_image()

    def _adjust_zoom(self, mult: float) -> None:
        self._zoom_mode = "custom"
        self._zoom_factor = max(0.15, min(4.0, self._zoom_factor * mult))
        self._render_pixmap()

    def _reset_zoom_fit(self) -> None:
        self._zoom_mode = "fit"
        self._render_pixmap()

    def _on_wheel_zoom(self, direction: int) -> None:
        self._adjust_zoom(1.15 if direction > 0 else 0.87)

    def _toggle_face_tags(self, checked: bool) -> None:
        self._show_face_tags = checked
        self._render_pixmap()

    def _toggle_info_drawer(self, checked: bool) -> None:
        self._show_info = checked
        self._info_drawer.setVisible(checked)
        self._update_info_drawer()
        self._render_pixmap()

    def _update_info_drawer(self) -> None:
        if not self._show_info:
            return
        p = Path(self._image_path)
        size_txt = "Unknown"
        if p.is_file():
            b = p.stat().st_size
            size_txt = f"{b / (1024 * 1024):.1f} MB" if b >= 1024 * 1024 else f"{b // 1024} KB"
        dims = (
            f"{self._image_size.width()} × {self._image_size.height()}"
            if self._raw_pixmap and not self._raw_pixmap.isNull()
            else "Unknown"
        )
        row = self._current_image_row()
        taken = row["taken_at"] if row is not None and "taken_at" in row.keys() and row["taken_at"] else "Not recorded"
        self._info_details_lbl.setText(
            f"File: {p.name}\nFolder: {p.parent.name}\nSize: {size_txt}\n"
            f"Dimensions: {dims}\nDate: {taken}"
        )

        while self._info_details_lay.count():
            w = self._info_details_lay.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        for key, val in (
            ("File", p.name),
            ("Folder", p.parent.name),
            ("Size", size_txt),
            ("Dimensions", dims),
            ("Date", taken),
        ):
            line = QWidget()
            hl = QHBoxLayout(line)
            hl.setContentsMargins(0, 0, 0, 0)
            hl.setSpacing(8)
            k_lbl = QLabel(key)
            k_lbl.setStyleSheet("font-size: 12px; color: #71717a; min-width: 74px;")
            hl.addWidget(k_lbl, alignment=Qt.AlignmentFlag.AlignTop)
            v_lbl = QLabel(str(val))
            v_lbl.setWordWrap(True)
            v_lbl.setStyleSheet("font-size: 12px; color: #f3f3f4;")
            hl.addWidget(v_lbl, stretch=1)
            self._info_details_lay.addWidget(line)

        while self._info_people_lay.count():
            w = self._info_people_lay.takeAt(0).widget()
            if w is not None:
                w.deleteLater()

        faces, names = self._refresh_faces_and_names()
        seen_pids = set()
        named_people: List[Tuple[Optional[int], str]] = []
        for f in faces:
            pid = f["person_id"]
            if pid:
                if pid in seen_pids:
                    continue
                seen_pids.add(pid)
                named_people.append((pid, names.get(pid, "Unnamed")))
            else:
                named_people.append((None, "Unassigned face"))

        if not named_people:
            self._info_people_lbl.setText("No faces detected")
            self._info_people_lbl.setVisible(True)
        else:
            self._info_people_lbl.setVisible(False)
            for pid, label in named_people:
                if pid is not None:
                    btn = QPushButton(label)
                    btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
                    btn.setCursor(Qt.CursorShape.PointingHandCursor)
                    btn.setToolTip(f"Open {label} in People")
                    btn.clicked.connect(lambda _=False, p_id=pid: self._open_person_in_app(p_id))
                    self._info_people_lay.addWidget(btn)
                else:
                    lbl = QLabel(label)
                    lbl.setStyleSheet("font-size: 12px; color: #a8a8b0; padding: 2px 6px 2px 0px;")
                    self._info_people_lay.addWidget(lbl)

    def _open_person_in_app(self, person_id: int) -> None:
        if self._on_person_clicked is not None:
            self._on_person_clicked(person_id)
            self.close()

    # ==================================================================
    # Favorites & Face Context Menu
    # ==================================================================

    def _update_favorite_icon(self) -> None:
        is_fav = False
        if self._collections is not None:
            row = self._current_image_row()
            if row is not None:
                is_fav = self._collections.is_favorite(row)
        icon_name = "favorites_filled" if is_fav else "favorites"
        color = "#3b82f6" if is_fav else "#f3f3f4"
        self._fav_btn.setIcon(get_icon(icon_name, 16, color))
        self._fav_btn.setToolTip(
            "Remove from favorites (F)" if is_fav else "Add to favorites (F)"
        )

    def _toggle_favorite(self) -> None:
        if self._collections is None:
            return
        row = self._current_image_row()
        if row is None:
            return
        self._collections.toggle_favorite(row)
        self._update_favorite_icon()
        if self._on_favorite_changed is not None:
            self._on_favorite_changed()

    def _on_face_clicked(self, face_row: dict, global_pos: QPoint) -> None:
        if not self._data_folder:
            return
        from autosorter.core.db import Database

        face_id = face_row["id"]
        with Database(self._data_folder / "library.db") as db:
            fresh_face = db.get_face_by_id(face_id)
            if not fresh_face:
                return
            person_name = "Unassigned"
            if fresh_face["person_id"]:
                person = db.get_person_by_id(fresh_face["person_id"])
                if person:
                    person_name = person["display_name"]

        menu = QMenu(self)
        title_act = menu.addAction(f"Person: {person_name}")
        title_act.setEnabled(False)
        menu.addSeparator()
        assign_act = menu.addAction("Assign / Move to person...")
        unassign_act = (
            menu.addAction("Not this person") if fresh_face["person_id"] else None
        )
        cover_act = (
            menu.addAction("Set as cover photo") if fresh_face["person_id"] else None
        )
        menu.addSeparator()
        similar_act = menu.addAction("Find similar faces")
        menu.addSeparator()
        delete_act = menu.addAction("Remove face permanently...")

        action = menu.exec(global_pos)
        if action == assign_act:
            from autosorter.app.people_panel import MoveFaceDialog

            dialog = MoveFaceDialog(fresh_face["person_id"], self._data_folder, self)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                from autosorter.core.db import Database

                target_id, new_name = dialog.get_result()
                with Database(self._data_folder / "library.db") as db:
                    if target_id == -1 and new_name:
                        db.create_person_for_face(face_id, new_name)
                    elif target_id and target_id > 0:
                        db.reassign_face(face_id, target_id)
                self._render_pixmap()
                self._update_info_drawer()
                self.changed.emit()
        elif action == unassign_act and unassign_act is not None:
            from autosorter.core.db import Database

            with Database(self._data_folder / "library.db") as db:
                db.unassign_face(face_id)
            self._render_pixmap()
            self._update_info_drawer()
            self.changed.emit()
        elif action == cover_act and cover_act is not None:
            from autosorter.core.db import Database

            with Database(self._data_folder / "library.db") as db:
                db.update_person_cover(fresh_face["person_id"], face_id, user_set=True)
            self.changed.emit()
        elif action == similar_act:
            from autosorter.app.similar_panel import SimilarPanel

            panel = SimilarPanel(self._data_folder, face_id)
            panel.show()
            self._similar_panels.append(panel)
        elif action == delete_act:
            from autosorter.app.people_panel import confirm_delete_faces
            from autosorter.core.face_edits import bulk_delete_faces

            if confirm_delete_faces(self, 1):
                if bulk_delete_faces(self._data_folder, [face_id]) > 0:
                    self._render_pixmap()
                    self._update_info_drawer()
                    self.changed.emit()

    # ==================================================================
    # Keyboard & Resize
    # ==================================================================

    def keyPressEvent(self, event: QKeyEvent) -> None:
        k = event.key()
        mods = event.modifiers()
        if mods & Qt.KeyboardModifier.ShiftModifier:
            step = 80
            if k == Qt.Key.Key_Left:
                self._pan_by(-step, 0)
                return
            if k == Qt.Key.Key_Right:
                self._pan_by(step, 0)
                return
            if k == Qt.Key.Key_Up:
                self._pan_by(0, -step)
                return
            if k == Qt.Key.Key_Down:
                self._pan_by(0, step)
                return
        if k == Qt.Key.Key_Up:
            self._pan_by(0, -80)
            return
        if k == Qt.Key.Key_Down:
            self._pan_by(0, 80)
            return
        if k == Qt.Key.Key_Left:
            self._step(-1)
            return
        if k == Qt.Key.Key_Right:
            self._step(1)
            return
        if k == Qt.Key.Key_Escape:
            self.close()
            return
        if k in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self._adjust_zoom(1.25)
            return
        if k == Qt.Key.Key_Minus:
            self._adjust_zoom(0.8)
            return
        if k == Qt.Key.Key_0:
            self._reset_zoom_fit()
            return
        if k == Qt.Key.Key_T:
            self._tags_btn.toggle()
            return
        if k == Qt.Key.Key_I:
            self._info_btn.toggle()
            return
        if k == Qt.Key.Key_F:
            self._toggle_favorite()
            return
        super().keyPressEvent(event)

    def _on_viewport_resized(self) -> None:
        # The viewport gets its new size only after resizeEvent. Fit mode never shows scroll bars,
        # so rendering here cannot resize the viewport again.
        if self._zoom_mode == "fit" and self._raw_pixmap is not None:
            self._render_pixmap()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._raw_pixmap is not None and not self._raw_pixmap.isNull():
            self._render_pixmap()
        else:
            vp = self._scroll.viewport().size()
            self._canvas.setFixedSize(max(1, vp.width()), max(1, vp.height()))

    def closeEvent(self, event) -> None:
        self._decode_timer.stop()
        self._forget_decoded()
        self._raw_pixmap = None
        self._canvas.clear()
        super().closeEvent(event)
        self.closed.emit()
