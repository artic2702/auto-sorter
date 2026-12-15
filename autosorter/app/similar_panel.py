"""
Similar Faces page — works both standalone in the sidebar and when launched
for a specific face from Photo Viewer.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPixmap, QPixmapCache
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from autosorter.app.icons import get_icon, get_icon_pixmap
from autosorter.app.theme import ThemeTokens, connect_theme_changed, get_theme_manager
from autosorter.app.widgets import (
    AvatarLabel,
    ElidedLabel,
    EmptyStateWidget,
    PageHeader,
    person_label_map,
)

if TYPE_CHECKING:
    from autosorter.app.main_window import MainWindow

log = logging.getLogger(__name__)

TOP_K = 24
MIN_SIMILARITY = 0.35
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
        tooltip: str = "",
        avatar_name: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._face_id = face_id
        self.setProperty("interactive", "subtle")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedWidth(78)
        if tooltip:
            self.setToolTip(tooltip)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 4, 4, 5)
        lay.setSpacing(4)
        lay.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)

        self._avatar = AvatarLabel(46)
        self._avatar.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._avatar.set_person(thumb_path, avatar_name or label_text)
        lay.addWidget(self._avatar, alignment=Qt.AlignmentFlag.AlignHCenter)

        lbl = ElidedLabel(label_text, Qt.TextElideMode.ElideRight)
        lbl.setFixedWidth(68)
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

        connect_theme_changed(self, "_on_theme_changed")

        pct = min(99, max(1, int(round(similarity * 100))))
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
        self._apply_theme(get_theme_manager().tokens)
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 20)
        root.setSpacing(12)

        self._header = PageHeader("Similar")
        self._header.setContentsMargins(6, 0, 6, 0)
        self._count_lbl = self._header.count_lbl
        root.addWidget(self._header)

        self._empty = EmptyStateWidget(
            "Need at least two recognized faces to compare. Scan a photo folder from Home first.",
            "Go to Home" if self._mw is not None else None,
        )
        if self._mw is not None:
            self._empty.action_triggered.connect(lambda: self._mw.navigate_to("home"))
        root.addWidget(self._empty, stretch=1)

        # Single outer vertical scroll area so the entire page scrolls smoothly as one
        self._content = QScrollArea()
        self._content.setWidgetResizable(True)
        self._content.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._content.setFrameShape(QFrame.Shape.NoFrame)

        body = QWidget()
        c_lay = QVBoxLayout(body)
        c_lay.setContentsMargins(0, 0, 0, 0)
        c_lay.setSpacing(12)

        # Face picker row (horizontally scrollable with arrow hints)
        self._picker_section = QWidget()
        pk_lay = QVBoxLayout(self._picker_section)
        pk_lay.setContentsMargins(0, 0, 0, 0)
        pk_lay.setSpacing(6)
        pk_hdr = QLabel("Choose a face to match")
        pk_hdr.setProperty("role", "sectionTitle")
        pk_hdr.setContentsMargins(6, 0, 6, 0)
        pk_lay.addWidget(pk_hdr)

        pk_bar = QHBoxLayout()
        pk_bar.setContentsMargins(6, 0, 6, 0)
        pk_bar.setSpacing(4)

        self._pk_left_btn = QPushButton()
        self._pk_left_btn.setProperty("variant", "icon")
        self._pk_left_btn.setFixedSize(24, 68)
        self._pk_left_btn.setToolTip("Scroll people left")
        self._pk_left_btn.clicked.connect(lambda: self._scroll_picker(-84))
        sp_l = self._pk_left_btn.sizePolicy()
        sp_l.setRetainSizeWhenHidden(True)
        self._pk_left_btn.setSizePolicy(sp_l)
        self._pk_left_btn.setVisible(False)
        pk_bar.addWidget(self._pk_left_btn)

        self._picker_scroll = QScrollArea()
        self._picker_scroll.setWidgetResizable(True)
        self._picker_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._picker_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._picker_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._picker_scroll.setFixedHeight(78)
        self._picker_scroll.horizontalScrollBar().valueChanged.connect(
            lambda _v: self._update_picker_arrows()
        )
        self._picker_scroll.horizontalScrollBar().rangeChanged.connect(
            lambda _a, _b: self._update_picker_arrows()
        )

        self._picker_row_w = QWidget()
        self._picker_row = QHBoxLayout(self._picker_row_w)
        self._picker_row.setContentsMargins(0, 0, 0, 0)
        self._picker_row.setSpacing(6)
        self._picker_row.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._picker_scroll.setWidget(self._picker_row_w)
        pk_bar.addWidget(self._picker_scroll, stretch=1)

        self._pk_right_btn = QPushButton()
        self._pk_right_btn.setProperty("variant", "icon")
        self._pk_right_btn.setFixedSize(24, 68)
        self._pk_right_btn.setToolTip("Scroll people right")
        self._pk_right_btn.clicked.connect(lambda: self._scroll_picker(84))
        sp_r = self._pk_right_btn.sizePolicy()
        sp_r.setRetainSizeWhenHidden(True)
        self._pk_right_btn.setSizePolicy(sp_r)
        self._pk_right_btn.setVisible(False)
        pk_bar.addWidget(self._pk_right_btn)
        pk_bar.addStretch(1)

        pk_lay.addLayout(pk_bar)
        c_lay.addWidget(self._picker_section)

        # Compact query summary row with "Open photo" right beside the selected face
        q_row = QHBoxLayout()
        q_row.setContentsMargins(6, 0, 6, 0)
        q_row.setSpacing(10)
        self._query_avatar = AvatarLabel(48)
        q_row.addWidget(self._query_avatar)

        self._query_name = QLabel("")
        self._query_name.setProperty("role", "sectionTitle")
        q_row.addWidget(self._query_name, alignment=Qt.AlignmentFlag.AlignVCenter)

        self._open_query_btn = QPushButton("Open photo")
        self._open_query_btn.setProperty("variant", "link")
        self._open_query_btn.setToolTip("Open this photo in the viewer")
        self._open_query_btn.clicked.connect(self._open_query_photo)
        q_row.addWidget(self._open_query_btn, alignment=Qt.AlignmentFlag.AlignVCenter)

        q_row.addStretch(1)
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

        self._no_matches_lbl = QLabel(
            "No close face matches found for this face yet."
        )
        self._no_matches_lbl.setProperty("role", "secondary")
        self._no_matches_lbl.setContentsMargins(6, 18, 6, 18)
        self._no_matches_lbl.setVisible(False)
        c_lay.addWidget(self._no_matches_lbl)

        self._grid_container = QWidget()
        self._grid = QGridLayout(self._grid_container)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(8)
        self._grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        c_lay.addWidget(self._grid_container)
        c_lay.addStretch(1)

        self._content.setWidget(body)
        root.addWidget(self._content, stretch=1)

    def _sync_picker_viewport(self) -> None:
        # Fit an exact number of 78 px chips + 6 px gaps so the last visible avatar never clips
        w = self._content.viewport().width() if self._content.isVisible() and self._content.viewport().width() > 640 else max(300, self.width() - 36)
        avail = max(168, w - 12 - 56)
        whole = max(2, (avail + 6) // 84)
        exact_w = whole * 78 + max(0, whole - 1) * 6
        self._picker_scroll.setMaximumWidth(exact_w)

    def _scroll_picker(self, delta: int) -> None:
        sb = self._picker_scroll.horizontalScrollBar()
        sb.setValue(max(0, min(sb.maximum(), sb.value() + delta)))

    def _update_picker_arrows(self) -> None:
        self._sync_picker_viewport()
        sb = self._picker_scroll.horizontalScrollBar()
        scrollable = sb.maximum() > 2
        self._pk_left_btn.setVisible(scrollable)
        self._pk_right_btn.setVisible(scrollable)
        if scrollable:
            self._pk_left_btn.setEnabled(sb.value() > 0)
            self._pk_right_btn.setEnabled(sb.value() < sb.maximum())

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
            self._header.set_count("")
            return

        try:
            from autosorter.core.db import Database
            from autosorter.core.face_embed import FaceRecognizer

            with Database(self._data_folder / "library.db") as db:
                all_faces = db.get_all_embeddings()
                if len(all_faces) < 2:
                    self._empty.setVisible(True)
                    self._content.setVisible(False)
                    self._header.set_count("")
                    return

                all_persons = db.get_all_persons()
                p_labels = person_label_map(all_persons)
                face_pid_map = {
                    r["id"]: r["person_id"]
                    for r in db._conn.execute(
                        "SELECT id, person_id FROM faces WHERE det_score > 0"
                    ).fetchall()
                }
                img_meta = {
                    r["id"]: (Path(r["path"]).name, r["taken_at"] or "")
                    for r in db.get_all_images_with_thumbs()
                }

                if self._query_face_id is None:
                    best = max(all_faces, key=lambda f: f["quality"] or 0.0)
                    self._query_face_id = best["id"]

                query_face = db.get_face_by_id(self._query_face_id)
                if query_face is None or query_face["embedding"] is None:
                    self._empty.setVisible(True)
                    self._content.setVisible(False)
                    self._header.set_count("")
                    return

                # Populate horizontally scrollable picker: ONE entry per person (named first, then unnamed)
                if self._mw is not None:
                    self._picker_section.setVisible(True)
                    candidates: List[Any] = []
                    seen_pids = set()
                    # Named people first, then unnamed people
                    ordered_persons = sorted(
                        all_persons,
                        key=lambda p: (
                            0 if p["name_is_user_set"] else 1,
                            p_labels.get(p["id"], "").lower(),
                            p["id"],
                        ),
                    )
                    emb_by_fid = {f["id"]: f for f in all_faces}
                    for p in ordered_persons:
                        pid = p["id"]
                        rep_face = None
                        cfid = p["cover_face_id"]
                        if cfid and cfid in emb_by_fid:
                            rep_face = emb_by_fid[cfid]
                        else:
                            # Fallback to highest-quality embedded face of this person
                            p_faces = [
                                f for f in all_faces if face_pid_map.get(f["id"]) == pid
                            ]
                            if p_faces:
                                rep_face = max(p_faces, key=lambda f: f["quality"] or 0.0)
                        if rep_face is not None:
                            lbl = p_labels.get(pid, "Unnamed")
                            candidates.append((pid, rep_face, lbl))
                            seen_pids.add(pid)

                    # Only fall back to unassigned faces if < 2 grouped people exist
                    if len(candidates) < 2:
                        unk_idx = 1
                        for f in all_faces:
                            pid = face_pid_map.get(f["id"])
                            if pid is None:
                                candidates.append((None, f, f"Unassigned {unk_idx}"))
                                unk_idx += 1
                            if len(candidates) >= 16:
                                break

                    q_pid = query_face["person_id"]
                    if q_pid is None or q_pid not in seen_pids:
                        lbl = (
                            p_labels.get(q_pid, "Unassigned face")
                            if q_pid
                            else "Unassigned face"
                        )
                        if not any(cf["id"] == query_face["id"] for _p, cf, _l in candidates):
                            candidates.insert(0, (q_pid, query_face, lbl))

                    for pid, cf, disp in candidates:
                        fname, taken = img_meta.get(cf["image_id"], ("", ""))
                        tip_parts = [p for p in (disp, fname, taken) if p]
                        is_sel = (
                            (q_pid is not None and pid == q_pid)
                            or cf["id"] == self._query_face_id
                        )
                        chip = _FacePickerChip(
                            cf["id"],
                            disp,
                            cf["thumb_path"],
                            selected=is_sel,
                            tooltip=" · ".join(tip_parts),
                            avatar_name=disp,
                        )
                        chip.clicked.connect(self._select_query_face)
                        self._picker_chips.append(chip)
                        self._picker_row.addWidget(chip)
                else:
                    self._picker_section.setVisible(False)

                # Query summary using consistent naming scheme
                q_pid = query_face["person_id"]
                q_name = p_labels.get(q_pid, "Unassigned face") if q_pid else "Unassigned face"
                self._query_avatar.set_person(query_face["thumb_path"], q_name)
                self._query_name.setText(q_name)
                self._query_image_id = query_face["image_id"]

                # Vectorized similarity search filtered by sensible threshold
                query_emb = FaceRecognizer.bytes_to_embedding(query_face["embedding"])
                results = self._find_similar(query_emb, query_face["image_id"], all_faces)

                # Map face -> consistent person label
                face_person_map = {}
                for row in db._conn.execute(
                    "SELECT id, person_id FROM faces WHERE det_score > 0"
                ).fetchall():
                    pid = row["person_id"]
                    face_person_map[row["id"]] = (
                        p_labels.get(pid, "Unassigned") if pid else "Unassigned"
                    )

            self._empty.setVisible(False)
            self._content.setVisible(True)

            self._header.set_count(
                f"{len(results)} close match{'' if len(results) == 1 else 'es'}"
            )
            if not results:
                self._grid_container.setVisible(False)
                self._no_matches_lbl.setVisible(True)
            else:
                self._no_matches_lbl.setVisible(False)
                self._grid_container.setVisible(True)
                for fid, sim, thumb, img_id in results:
                    tile = _SimilarResultTile(
                        img_id, sim, thumb, face_person_map.get(fid, "Unassigned")
                    )
                    tile.clicked.connect(self._open_image_by_id)
                    self._result_tiles.append(tile)
                self._relayout_results(force=True)

            QTimer.singleShot(0, self._update_picker_arrows)
        except Exception:
            log.exception("Failed loading Similar faces")
            self._empty.setVisible(True)
            self._content.setVisible(False)
            self._header.set_count("")

    def _select_query_face(self, face_id: int) -> None:
        self._query_face_id = face_id
        self.refresh()

    def _open_query_photo(self) -> None:
        if hasattr(self, "_query_image_id"):
            self._open_image_by_id(self._query_image_id)

    def _open_image_by_id(self, image_id: int) -> None:
        if self._data_folder is None:
            return
        from autosorter.core.db import Database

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

    def _find_similar(
        self, query_emb: Any, query_image_id: int, all_faces: list
    ) -> list:
        import numpy as np
        from autosorter.core.face_embed import FaceRecognizer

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
        order = np.argsort(sims)[::-1]
        out = []
        for i in order:
            sim = float(sims[i])
            if sim < MIN_SIMILARITY:
                break
            # Skip near-identical / self-crop duplicate embeddings
            if sim >= 0.999 or (image_ids[i] == query_image_id and sim >= 0.998):
                continue
            out.append((face_ids[i], sim, thumb_paths[i], image_ids[i]))
            if len(out) >= TOP_K:
                break
        return out

    def _relayout_results(self, force: bool = False) -> None:
        if not self._result_tiles:
            return
        avail = max(240, self._content.viewport().width())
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
        self._relayout_results()
        self._update_picker_arrows()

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

    def _apply_theme(self, t: ThemeTokens) -> None:
        self._pk_left_btn.setIcon(get_icon("chevron_left", 15, t.text_secondary))
        self._pk_right_btn.setIcon(get_icon("chevron_right", 15, t.text_secondary))
        self._open_query_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {t.text_secondary}; "
            f"padding: 2px 4px; font-size: 13px; }}"
            f"QPushButton:hover {{ color: {t.text_primary}; background-color: {t.bg_hover}; border-radius: 6px; }}"
        )

    def _on_theme_changed(self, t: ThemeTokens) -> None:
        self._apply_theme(t)
        for chip in self._picker_chips:
            chip.set_selected(chip._face_id == self._query_face_id)

    def _relayout_on_show(self) -> None:
        self._update_picker_arrows()
