"""
Similar Faces page — works both standalone in the sidebar and when launched
for a specific face from Photo Viewer.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPixmap, QPixmapCache
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from autosorter.app.icons import get_icon_pixmap
from autosorter.app.theme import ThemeTokens, get_theme_manager
from autosorter.app.widgets import AvatarLabel, ElidedLabel, EmptyStateWidget
from autosorter.core.db import Database
from autosorter.core.face_embed import FaceRecognizer

if TYPE_CHECKING:
    from autosorter.app.main_window import MainWindow

log = logging.getLogger(__name__)

TOP_K = 24
_RESULT_CELL_W = 124
_RESULT_THUMB_SZ = 112


class _FacePickerChip(QFrame):
    """Compact clickable circular face chip for picking which face to match."""

    clicked = Signal(int)

    def __init__(
        self,
        face_id: int,
        label_text: str,
        thumb_path: Optional[str],
        selected: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._face_id = face_id
        self.setProperty("interactive", "subtle")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedWidth(82)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 6)
        lay.setSpacing(4)
        lay.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self._avatar = AvatarLabel(54)
        self._avatar.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._avatar.set_person(thumb_path, label_text)
        lay.addWidget(self._avatar, alignment=Qt.AlignmentFlag.AlignHCenter)

        lbl = ElidedLabel(label_text, Qt.TextElideMode.ElideRight)
        lbl.setFixedWidth(72)
        lbl.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        lbl.setProperty("role", "caption")
        lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(lbl)

        self.set_selected(selected)

    def set_selected(self, selected: bool) -> None:
        t = get_theme_manager().tokens
        if selected:
            self.setStyleSheet(
                f"_FacePickerChip {{ background-color: {t.accent_tint}; "
                f"border: 1px solid {t.accent}; border-radius: 8px; }}"
            )
        else:
            self.setStyleSheet("")

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit(self._face_id)
        super().mouseReleaseEvent(event)


class _SimilarResultTile(QFrame):
    """Borderless similar-face result tile with rounded crop and match percentage."""

    clicked = Signal(int)

    def __init__(
        self,
        image_id: int,
        similarity: float,
        thumb_path: Optional[str],
        person_label: str,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._image_id = image_id
        self._thumb_path = thumb_path
        self.setProperty("interactive", "subtle")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedWidth(_RESULT_CELL_W)
        self.setToolTip("Click to view full photo")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 8)
        lay.setSpacing(5)
        lay.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        self._img_lbl = QLabel()
        self._img_lbl.setFixedSize(_RESULT_THUMB_SZ, _RESULT_THUMB_SZ)
        self._img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._img_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._set_rounded_thumb(self._img_lbl, thumb_path)
        lay.addWidget(self._img_lbl)

        get_theme_manager().theme_changed.connect(self._on_theme_changed)

        pct = max(0, min(100, int(round(similarity * 100))))
        score_lbl = QLabel(f"{pct}% match")
        score_lbl.setStyleSheet("font-size: 13px; font-weight: 500;")
        score_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(score_lbl)

        who_lbl = ElidedLabel(person_label, Qt.TextElideMode.ElideRight)
        who_lbl.setFixedWidth(_RESULT_THUMB_SZ)
        who_lbl.setProperty("role", "caption")
        who_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(who_lbl)

    def _on_theme_changed(self, _t: ThemeTokens) -> None:
        self._set_rounded_thumb(self._img_lbl, self._thumb_path)

    @staticmethod
    def _set_rounded_thumb(lbl: QLabel, thumb_path: Optional[str]) -> None:
        if thumb_path and Path(thumb_path).is_file():
            key = f"sim_thumb:{_RESULT_THUMB_SZ}:{thumb_path}"
            pm = QPixmapCache.find(key)
            if pm is None or pm.isNull():
                raw = QPixmap(thumb_path)
                if not raw.isNull():
                    scaled = raw.scaled(
                        _RESULT_THUMB_SZ,
                        _RESULT_THUMB_SZ,
                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    cx = max(0, (scaled.width() - _RESULT_THUMB_SZ) // 2)
                    cy = max(0, (scaled.height() - _RESULT_THUMB_SZ) // 2)
                    cropped = scaled.copy(cx, cy, _RESULT_THUMB_SZ, _RESULT_THUMB_SZ)
                    pm = QPixmap(_RESULT_THUMB_SZ, _RESULT_THUMB_SZ)
                    pm.fill(Qt.GlobalColor.transparent)
                    p = QPainter(pm)
                    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    path = QPainterPath()
                    path.addRoundedRect(0, 0, _RESULT_THUMB_SZ, _RESULT_THUMB_SZ, 8, 8)
                    p.setClipPath(path)
                    p.drawPixmap(0, 0, cropped)
                    p.end()
                    QPixmapCache.insert(key, pm)
            if pm is not None and not pm.isNull():
                lbl.setStyleSheet("background: transparent;")
                lbl.setPixmap(pm)
                return

        t = get_theme_manager().tokens
        lbl.setStyleSheet(f"background-color: {t.bg_hover}; border-radius: 8px;")
        lbl.setPixmap(get_icon_pixmap("person", 26, t.text_secondary))

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            self.clicked.emit(self._image_id)
        super().mouseReleaseEvent(event)


class SimilarPanel(QWidget):
    """Quiet Similar Faces page & standalone query panel."""

    def __init__(
        self,
        data_folder: Optional[Path] = None,
        query_face_id: Optional[int] = None,
        parent: Optional[QWidget] = None,
        main_window: Optional["MainWindow"] = None,
    ) -> None:
        super().__init__(parent)
        self._data_folder = data_folder
        self._query_face_id = query_face_id
        self._mw = main_window
        self._result_tiles: List[_SimilarResultTile] = []
        self._picker_chips: List[_FacePickerChip] = []
        self._viewers: list = []
        self._last_cols = 0

        if main_window is None:
            self.setWindowTitle("Similar Faces")
            self.resize(780, 560)
            self.setMinimumSize(460, 340)

        self._build_ui()
        get_theme_manager().theme_changed.connect(self._on_theme_changed)
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 20)
        root.setSpacing(14)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(6, 0, 6, 0)
        hdr.setSpacing(10)

        title = QLabel("Similar")
        title.setProperty("role", "pageTitle")
        hdr.addWidget(title)

        self._subtitle = QLabel("Visual matches across your scanned faces")
        self._subtitle.setProperty("role", "caption")
        hdr.addWidget(self._subtitle, alignment=Qt.AlignmentFlag.AlignBottom)
        hdr.addStretch(1)
        root.addLayout(hdr)

        self._empty = EmptyStateWidget(
            "Need at least two recognized faces to compare. Scan a photo folder from Home first.",
            "Go to Home" if self._mw is not None else None,
        )
        if self._mw is not None:
            self._empty.action_triggered.connect(lambda: self._mw.navigate_to("home"))
        root.addWidget(self._empty, stretch=1)

        self._content = QWidget()
        c_lay = QVBoxLayout(self._content)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(14)

        # Face picker row (shown in sidebar mode so user can choose any face)
        self._picker_section = QWidget()
        pk_lay = QVBoxLayout(self._picker_section)
        pk_lay.setContentsMargins(0, 0, 0, 0)
        pk_lay.setSpacing(8)
        pk_hdr = QLabel("Choose a face to match")
        pk_hdr.setProperty("role", "sectionTitle")
        pk_hdr.setContentsMargins(6, 0, 6, 0)
        pk_lay.addWidget(pk_hdr)

        self._picker_row_w = QWidget()
        self._picker_row = QHBoxLayout(self._picker_row_w)
        self._picker_row.setContentsMargins(6, 0, 6, 0)
        self._picker_row.setSpacing(8)
        self._picker_row.setAlignment(Qt.AlignmentFlag.AlignLeft)
        pk_lay.addWidget(self._picker_row_w)
        c_lay.addWidget(self._picker_section)

        # Query summary row
        q_row = QHBoxLayout()
        q_row.setContentsMargins(6, 0, 6, 0)
        q_row.setSpacing(12)
        self._query_avatar = AvatarLabel(56)
        q_row.addWidget(self._query_avatar)

        q_info = QVBoxLayout()
        q_info.setSpacing(2)
        self._query_name = QLabel("")
        self._query_name.setProperty("role", "sectionTitle")
        q_info.addWidget(self._query_name)
        self._query_meta = QLabel("")
        self._query_meta.setProperty("role", "caption")
        q_info.addWidget(self._query_meta)
        q_row.addLayout(q_info, stretch=1)

        self._open_query_btn = QPushButton("Open photo")
        self._open_query_btn.setProperty("variant", "link")
        self._open_query_btn.setProperty("edge", "right")
        self._open_query_btn.clicked.connect(self._open_query_photo)
        q_row.addWidget(self._open_query_btn)
        c_lay.addLayout(q_row)

        div_row = QHBoxLayout()
        div_row.setContentsMargins(6, 0, 6, 0)
        div = QFrame()
        div.setObjectName("SectionDivider")
        div.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        div.setFrameShape(QFrame.Shape.NoFrame)
        div.setFixedHeight(1)
        div_row.addWidget(div)
        c_lay.addLayout(div_row)

        res_hdr = QLabel("Closest matches")
        res_hdr.setProperty("role", "sectionTitle")
        res_hdr.setContentsMargins(6, 0, 6, 0)
        c_lay.addWidget(res_hdr)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._grid_container = QWidget()
        self._grid = QGridLayout(self._grid_container)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(8)
        self._grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._scroll.setWidget(self._grid_container)
        c_lay.addWidget(self._scroll, stretch=1)

        root.addWidget(self._content, stretch=1)

    def on_folder_changed(self) -> None:
        self._data_folder = self._mw.data_folder if self._mw else None
        self._query_face_id = None
        self.refresh()

    def on_hide(self) -> None:
        self._clear_results()
        self._clear_picker()

    def refresh(self) -> None:
        if self._mw is not None:
            self._data_folder = self._mw.data_folder
        self._clear_results()
        self._clear_picker()

        if self._data_folder is None or not (self._data_folder / "library.db").is_file():
            self._empty.setVisible(True)
            self._content.setVisible(False)
            return

        try:
            with Database(self._data_folder / "library.db") as db:
                all_faces = db.get_all_embeddings()
                if len(all_faces) < 2:
                    self._empty.setVisible(True)
                    self._content.setVisible(False)
                    return

                persons_by_id = {p["id"]: p for p in db.get_all_persons()}

                if self._query_face_id is None:
                    # Pick highest-quality face from a visible person (or first embedded face)
                    best = max(all_faces, key=lambda f: f["quality"] or 0.0)
                    self._query_face_id = best["id"]

                query_face = db.get_face_by_id(self._query_face_id)
                if query_face is None or query_face["embedding"] is None:
                    self._empty.setVisible(True)
                    self._content.setVisible(False)
                    return

                # Populate face picker strip in sidebar mode
                if self._mw is not None:
                    self._picker_section.setVisible(True)
                    candidates: List[Any] = []
                    seen_p = set()
                    for p in persons_by_id.values():
                        if p["cover_face_id"]:
                            cf = db.get_face_by_id(p["cover_face_id"])
                            if cf and cf["embedding"] is not None:
                                candidates.append((cf, p["display_name"] if p["name_is_user_set"] else "Unnamed"))
                                seen_p.add(cf["id"])
                        if len(candidates) >= 12:
                            break
                    for f in all_faces:
                        if len(candidates) >= 12:
                            break
                        if f["id"] not in seen_p:
                            candidates.append((f, f"Face #{f['id']}"))
                    if query_face["id"] not in {c[0]["id"] for c in candidates}:
                        candidates.insert(0, (query_face, "Selected"))
                    for cf, lbl in candidates[:10]:
                        chip = _FacePickerChip(
                            cf["id"], lbl, cf["thumb_path"], selected=(cf["id"] == self._query_face_id)
                        )
                        chip.clicked.connect(self._select_query_face)
                        self._picker_chips.append(chip)
                        self._picker_row.addWidget(chip)
                else:
                    self._picker_section.setVisible(False)

                # Query summary
                q_person = persons_by_id.get(query_face["person_id"])
                q_name = (
                    q_person["display_name"]
                    if q_person and q_person["name_is_user_set"]
                    else ("Unnamed person" if q_person else "Unassigned face")
                )
                self._query_avatar.set_person(query_face["thumb_path"], q_name)
                self._query_name.setText(q_name)
                self._query_image_id = query_face["image_id"]
                self._query_meta.setText(
                    f"Detection confidence {query_face['det_score']:.0%}"
                )

                # Run vectorized similarity search
                query_emb = FaceRecognizer.bytes_to_embedding(query_face["embedding"])
                results = self._find_similar(query_emb, all_faces)

                # Map face -> person label
                face_person_map = {}
                for row in db._conn.execute(
                    "SELECT id, person_id FROM faces WHERE det_score > 0"
                ).fetchall():
                    pid = row["person_id"]
                    p = persons_by_id.get(pid)
                    if p:
                        face_person_map[row["id"]] = (
                            p["display_name"] if p["name_is_user_set"] else "Unnamed"
                        )
                    else:
                        face_person_map[row["id"]] = "Unassigned"

            self._empty.setVisible(False)
            self._content.setVisible(True)

            for fid, sim, thumb, img_id in results:
                tile = _SimilarResultTile(
                    img_id, sim, thumb, face_person_map.get(fid, "Unassigned")
                )
                tile.clicked.connect(self._open_image_by_id)
                self._result_tiles.append(tile)
            self._relayout_picker()
            self._relayout_results(force=True)
        except Exception:
            log.exception("Failed loading Similar faces")
            self._empty.setVisible(True)
            self._content.setVisible(False)

    def _select_query_face(self, face_id: int) -> None:
        self._query_face_id = face_id
        self.refresh()

    def _open_query_photo(self) -> None:
        if hasattr(self, "_query_image_id"):
            self._open_image_by_id(self._query_image_id)

    def _open_image_by_id(self, image_id: int) -> None:
        if self._data_folder is None:
            return
        with Database(self._data_folder / "library.db") as db:
            img = db.get_image_by_id(image_id)
            if not img:
                return
            faces = db.get_faces_for_image(image_id)
        if self._mw:
            self._mw._open_photo_viewer(img)
        else:
            from autosorter.app.photo_viewer import PhotoViewer

            v = PhotoViewer(img["path"], faces, data_folder=self._data_folder)
            v.show()
            self._viewers.append(v)

    def _find_similar(self, query_emb: np.ndarray, all_faces: list) -> list:
        face_ids, image_ids, thumb_paths, embeddings = [], [], [], []
        for f in all_faces:
            if f["id"] == self._query_face_id or f["embedding"] is None:
                continue
            face_ids.append(f["id"])
            image_ids.append(f["image_id"])
            thumb_paths.append(f["thumb_path"])
            embeddings.append(FaceRecognizer.bytes_to_embedding(f["embedding"]))
        if not embeddings:
            return []
        mat = np.stack(embeddings)
        sims = mat @ query_emb
        order = np.argsort(sims)[::-1][:TOP_K]
        return [
            (face_ids[i], float(sims[i]), thumb_paths[i], image_ids[i])
            for i in order
        ]

    def _relayout_picker(self) -> None:
        if not self._picker_chips:
            return
        avail = max(280, self.width() - 48)
        max_chips = max(3, (avail + 8) // 90)
        sel_idx = next(
            (i for i, ch in enumerate(self._picker_chips) if ch._face_id == self._query_face_id),
            0,
        )
        shown = 0
        for i, chip in enumerate(self._picker_chips):
            keep = i == sel_idx or shown < max_chips - (1 if sel_idx >= max_chips else 0)
            chip.setVisible(keep)
            if keep:
                shown += 1

    def _relayout_results(self, force: bool = False) -> None:
        if not self._result_tiles:
            return
        avail = max(240, self._scroll.viewport().width())
        cols = max(2, (avail + 8) // (_RESULT_CELL_W + 8))
        if len(self._result_tiles) > cols and len(self._result_tiles) % cols == 1 and cols > 2:
            cols -= 1
        if cols == self._last_cols and not force:
            return
        self._last_cols = cols
        while self._grid.count():
            self._grid.takeAt(0)
        for i, tile in enumerate(self._result_tiles):
            self._grid.addWidget(tile, i // cols, i % cols)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._relayout_picker()
        self._relayout_results()

    def _clear_results(self) -> None:
        self._result_tiles.clear()
        self._last_cols = 0
        while self._grid.count():
            item = self._grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _clear_picker(self) -> None:
        self._picker_chips.clear()
        while self._picker_row.count():
            item = self._picker_row.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _on_theme_changed(self, _t: ThemeTokens) -> None:
        for chip in self._picker_chips:
            chip.set_selected(chip._face_id == self._query_face_id)
