"""
People page — borderless circular avatar grid, inline rename, merge, hide with Undo,
and inline Person Detail view with virtualized face grid & correction menu.
"""

from __future__ import annotations

from collections import defaultdict
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence

from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QItemSelection,
    QModelIndex,
    QRect,
    QSize,
    Qt,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QIcon,
    QImageReader,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPixmapCache,
)
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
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
    friendly_export_error,
    person_label_map,
)
from autosorter.core.db import Database
from autosorter.core.export_worker import ExportWorker

if TYPE_CHECKING:
    from autosorter.app.main_window import MainWindow

log = logging.getLogger(__name__)

_PERSON_AVATAR_SIZE = 92
_PERSON_CELL_W = 112
_DETAIL_FACE_SIZE = 136
_DETAIL_GAP = 6


# ======================================================================
# Dialogs: Merge & Move Face (clean neutral theme)
# ======================================================================

class _MergePersonRow(QFrame):
    """Clickable person row inside MergePersonDialog with circular avatar and selected state."""

    selected = Signal(int, str)
    activated = Signal(int, str)

    def __init__(
        self,
        person_id: int,
        name: str,
        count: int,
        thumb_path: Optional[str],
        avatar_name: str,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._person_id = person_id
        self._name = name
        self._is_selected = False
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(48)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 12, 6)
        lay.setSpacing(10)

        avatar = AvatarLabel(34)
        avatar.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        avatar.set_person(thumb_path, avatar_name)
        lay.addWidget(avatar)

        lbl = ElidedLabel(name)
        lbl.setStyleSheet("font-size: 13px; font-weight: 500; background: transparent;")
        lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(lbl, stretch=1)

        cnt = QLabel(f"{count:,} photo{'' if count == 1 else 's'}")
        cnt.setProperty("role", "caption")
        cnt.setStyleSheet("background: transparent;")
        cnt.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(cnt)

        self._apply_style()

    def set_selected(self, sel: bool) -> None:
        if self._is_selected != sel:
            self._is_selected = sel
            self._apply_style()

    def _apply_style(self) -> None:
        t = get_theme_manager().tokens
        if self._is_selected:
            self.setStyleSheet(
                f"_MergePersonRow {{ background-color: {t.accent_tint}; "
                f"border: 1px solid {t.accent}; border-radius: 6px; }}"
            )
        else:
            self.setStyleSheet(
                f"_MergePersonRow {{ background-color: transparent; border: 1px solid transparent; border-radius: 6px; }}"
                f"_MergePersonRow:hover {{ background-color: {t.bg_hover}; }}"
            )

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(self._person_id, self._name)
        super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.activated.emit(self._person_id, self._name)
        super().mouseDoubleClickEvent(event)


def _merge_with_undo(data_folder: Path, src_id: int, target_id: int):
    """Merge src_id into target_id and return (src_name, target_name, undo_callback)."""
    with Database(data_folder / "library.db") as db:
        src_p = db.get_person_by_id(src_id)
        dst_p = db.get_person_by_id(target_id)
        all_p = db.get_all_persons()
        labels = person_label_map(all_p)
        src_name = labels.get(src_id, src_p["display_name"] if src_p else "Person")
        dst_name = labels.get(target_id, dst_p["display_name"] if dst_p else "Person")
        merge = db.merge_persons(src_id, target_id)

    if merge and merge["source"]["name_is_user_set"] and not merge["target"]["name_is_user_set"]:
        # The typed name was kept, so what the user sees is the unnamed person joining the named one
        src_name, dst_name = dst_name, src_name

    def _undo() -> None:
        if merge:
            with Database(data_folder / "library.db") as db:
                db.undo_merge(merge)

    return src_name, dst_name, _undo


class MergePersonDialog(QDialog):
    """Centered, opaque 420 px modal card with dimmed backdrop and scrollable person rows."""

    def __init__(
        self,
        source_person_id: int,
        source_name: str,
        data_folder: Path,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._source_id = source_person_id
        self._source_name = source_name
        self._data_folder = data_folder
        self._selected_target_id: Optional[int] = None
        self._selected_target_name: str = ""
        self._rows: List[_MergePersonRow] = []
        self._backdrop: Optional[QWidget] = None

        self.setModal(True)
        self.setWindowTitle(f"Merge \"{source_name}\"")
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self._build_ui()

    def _build_ui(self) -> None:
        t = get_theme_manager().tokens
        outer = QVBoxLayout(self)
        outer.setContentsMargins(12, 12, 12, 14)

        self._card = QFrame()
        self._card.setObjectName("MergeModalCard")
        self._card.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._card.setFixedWidth(420)
        self._card.setStyleSheet(
            f"#MergeModalCard {{ background-color: {t.bg_elevated}; "
            f"border: 1px solid {t.border_control}; border-radius: 10px; }}"
        )

        layout = QVBoxLayout(self._card)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        hdr = QLabel(f"Merge \"{self._source_name}\" into")
        hdr.setProperty("role", "sectionTitle")
        hdr.setStyleSheet("font-size: 15px; font-weight: 600;")
        hdr.setWordWrap(True)
        layout.addWidget(hdr)

        sub = QLabel("Photos will move to the person you choose.")
        sub.setProperty("role", "secondary")
        layout.addWidget(sub)

        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("Filter by name")
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.textChanged.connect(self._populate_list)
        layout.addWidget(self._search_edit)

        self._list_scroll = QScrollArea()
        self._list_scroll.setWidgetResizable(True)
        self._list_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list_scroll.setFixedHeight(248)
        self._list_scroll.setStyleSheet(
            f"QScrollArea {{ background-color: {t.bg_content}; "
            f"border: 1px solid {t.border_hairline}; border-radius: 8px; }}"
        )

        self._list_body = QWidget()
        self._list_body.setStyleSheet(f"background-color: {t.bg_content};")
        self._list_lay = QVBoxLayout(self._list_body)
        self._list_lay.setContentsMargins(6, 6, 6, 6)
        self._list_lay.setSpacing(2)
        self._list_lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._list_scroll.setWidget(self._list_body)
        layout.addWidget(self._list_scroll)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 6, 0, 0)
        btn_row.setSpacing(8)
        btn_row.addStretch(1)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        self._merge_btn = QPushButton("Merge")
        self._merge_btn.setProperty("variant", "primary")
        self._merge_btn.setEnabled(False)
        self._merge_btn.clicked.connect(self.accept)
        btn_row.addWidget(self._merge_btn)
        layout.addLayout(btn_row)

        outer.addWidget(self._card)
        self._populate_list()

    def paintEvent(self, event) -> None:
        # Soft pre-rendered style multi-ring shadow around opaque card (no blur effect)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        r = self._card.geometry()
        for spread, alpha in ((8, 18), (5, 28), (2, 42)):
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, alpha))
            p.drawRoundedRect(
                r.adjusted(-spread, -spread + 2, spread, spread + 2), 10 + spread // 2, 10 + spread // 2
            )
        p.end()
        super().paintEvent(event)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        pw = self.parentWidget()
        host = pw.window() if pw is not None else None
        if host is not None and host.isVisible():
            if self._backdrop is None:
                self._backdrop = QWidget(host)
                self._backdrop.setStyleSheet("background-color: rgba(0, 0, 0, 125);")
                self._backdrop.setGeometry(host.rect())
                self._backdrop.show()
                self._backdrop.raise_()
            self.adjustSize()
            center = host.mapToGlobal(host.rect().center())
            self.move(center.x() - self.width() // 2, center.y() - self.height() // 2)
            self.raise_()

    def _clear_backdrop(self) -> None:
        if self._backdrop is not None:
            self._backdrop.hide()
            self._backdrop.deleteLater()
            self._backdrop = None

    def done(self, result: int) -> None:
        self._clear_backdrop()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._clear_backdrop()
        super().closeEvent(event)

    def _populate_list(self) -> None:
        self._rows.clear()
        self._selected_target_id = None
        self._selected_target_name = ""
        self._merge_btn.setEnabled(False)
        while self._list_lay.count():
            w = self._list_lay.takeAt(0).widget()
            if w is not None:
                w.deleteLater()

        query = self._search_edit.text().strip().lower()
        with Database(self._data_folder / "library.db") as db:
            persons = db.get_all_persons()
            labels = person_label_map(persons)
            for p in persons:
                if p["id"] == self._source_id:
                    continue
                disp = labels.get(p["id"], p["display_name"])
                if query and query not in disp.lower():
                    continue
                thumb_path = None
                if p["cover_face_id"]:
                    cf = db.get_face_by_id(p["cover_face_id"])
                    if cf and cf["thumb_path"]:
                        thumb_path = cf["thumb_path"]
                row = _MergePersonRow(
                    p["id"], disp, p["face_count"], thumb_path, p["display_name"]
                )
                row.selected.connect(self._on_row_selected)
                row.activated.connect(self._on_row_activated)
                self._rows.append(row)
                self._list_lay.addWidget(row)

    def _on_row_selected(self, person_id: int, name: str) -> None:
        self._selected_target_id = person_id
        self._selected_target_name = name
        for r in self._rows:
            r.set_selected(r._person_id == person_id)
        self._merge_btn.setEnabled(True)

    def _on_row_activated(self, person_id: int, name: str) -> None:
        self._on_row_selected(person_id, name)
        self.accept()

    def get_selected_target_id(self) -> Optional[int]:
        return self._selected_target_id


def bulk_reassign_faces(
    data_folder: Path,
    face_ids: Sequence[int],
    target_person_id: Optional[int],
    new_person_name: Optional[str] = None,
) -> tuple[int, str]:
    """Shift one or more faces to an existing person or newly created person."""
    unique_ids = list(dict.fromkeys(int(fid) for fid in face_ids if fid is not None))
    if not unique_ids:
        return 0, ""

    with Database(data_folder / "library.db") as db:
        old_pids = set()
        for fid in unique_ids:
            row = db.get_face_by_id(fid)
            if row and row["person_id"] is not None:
                old_pids.add(int(row["person_id"]))

        if target_person_id == -1 and new_person_name and new_person_name.strip():
            clean_name = new_person_name.strip()
            dest_pid = db.create_person_for_face(unique_ids[0], clean_name)
            db.rename_person(dest_pid, clean_name)
            remaining = unique_ids[1:]
        elif target_person_id is not None and target_person_id > 0:
            dest_pid = int(target_person_id)
            remaining = unique_ids
        else:
            return 0, ""

        if remaining:
            placeholders = ",".join("?" for _ in remaining)
            db._conn.execute(
                f"UPDATE faces SET person_id = ?, assign_source = 'user', assign_conf = 1.0 "
                f"WHERE id IN ({placeholders})",
                [dest_pid, *remaining],
            )
            db._commit()

        for pid in ({dest_pid} | old_pids):
            db.recompute_person_centroid(pid)

        dest_row = db.get_person_by_id(dest_pid)
        dest_name = dest_row["display_name"] if dest_row else "Person"
    return len(unique_ids), dest_name


def bulk_unassign_faces(data_folder: Path, face_ids: Sequence[int]) -> int:
    """Move selected faces out of their assigned person back to Unassigned Faces."""
    unique_ids = list(dict.fromkeys(int(fid) for fid in face_ids if fid is not None))
    if not unique_ids:
        return 0

    with Database(data_folder / "library.db") as db:
        old_pids = set()
        for fid in unique_ids:
            row = db.get_face_by_id(fid)
            if row and row["person_id"] is not None:
                old_pids.add(int(row["person_id"]))

        placeholders = ",".join("?" for _ in unique_ids)
        db._conn.execute(
            f"UPDATE faces SET person_id = NULL, assign_source = 'user', assign_conf = NULL "
            f"WHERE id IN ({placeholders})",
            unique_ids,
        )
        db._commit()
        for pid in old_pids:
            db.recompute_person_centroid(pid)
    return len(unique_ids)


def confirm_delete_faces(parent: Optional[QWidget], count: int) -> bool:
    """Confirm permanent face removal without deleting original photo files."""
    if count <= 0:
        return False
    noun = "this face detection" if count == 1 else f"{count} face detections"
    title = "Remove Face Permanently" if count == 1 else "Remove Faces Permanently"
    reply = QMessageBox.question(
        parent,
        title,
        f"Permanently remove {noun}? Your original photo files will not be deleted.",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.No,
    )
    return reply == QMessageBox.StandardButton.Yes


def bulk_delete_faces(data_folder: Path, face_ids: Sequence[int]) -> int:
    """Permanently delete unwanted/non-face detections while guarding against re-detection."""
    unique_ids = list(dict.fromkeys(int(fid) for fid in face_ids if fid is not None))
    if not unique_ids:
        return 0

    face_thumbs_root = (data_folder / "face_thumbs").resolve()
    removed = 0
    candidate_thumbs: List[Path] = []
    with Database(data_folder / "library.db") as db:
        old_pids: set[int] = set()
        affected_image_ids: set[int] = set()
        for fid in unique_ids:
            row = db.get_face_by_id(fid)
            if not row:
                continue
            removed += 1
            affected_image_ids.add(int(row["image_id"]))
            if row["person_id"] is not None:
                old_pids.add(int(row["person_id"]))
            if row["thumb_path"]:
                candidate_thumbs.append(Path(row["thumb_path"]))

        if removed == 0:
            return 0

        placeholders = ",".join("?" for _ in unique_ids)
        with db.transaction():
            db._conn.execute(
                f"DELETE FROM faces WHERE id IN ({placeholders})",
                unique_ids,
            )
            # Keep a sentinel row on images left with 0 faces so future scans won't re-detect them.
            for img_id in affected_image_ids:
                cnt = db._conn.execute(
                    "SELECT COUNT(*) FROM faces WHERE image_id = ?",
                    (img_id,),
                ).fetchone()[0]
                if cnt == 0:
                    db.mark_no_faces(img_id)

        for pid in old_pids:
            db.recompute_person_centroid(pid)

        for tp in candidate_thumbs:
            try:
                resolved = tp.resolve()
                if face_thumbs_root not in resolved.parents:
                    continue
                still_used = db._conn.execute(
                    "SELECT 1 FROM faces WHERE thumb_path = ? LIMIT 1",
                    (str(tp),),
                ).fetchone()
                if still_used is None and resolved.is_file():
                    resolved.unlink()
            except OSError:
                pass

    return removed


def recheck_unassigned_faces(
    data_folder: Path,
    min_sim: float = 0.48,
    strong_sim: float = 0.55,
    top_k: int = 5,
    min_top_k: float = 0.44,
    min_margin: float = 0.02,
) -> Dict[str, int]:
    """Match unassigned faces against existing people using centroid & top-K checks."""
    import numpy as np

    from autosorter.core.cluster import pick_cover_faces
    from autosorter.core.face_embed import FaceRecognizer

    with Database(data_folder / "library.db") as db:
        unknown_faces = db.get_unknown_faces()
        persons = [p for p in db.get_all_persons() if p["centroid"]]
        if not unknown_faces or not persons:
            return {}

        labels = person_label_map(db.get_all_persons())
        person_ids = [int(p["id"]) for p in persons]
        centroids = np.stack([FaceRecognizer.bytes_to_embedding(p["centroid"]) for p in persons])
        person_members: Dict[int, Any] = {}  # person id -> one embedding per row
        people_in_image: Dict[int, List[int]] = defaultdict(list)  # image id -> rows in centroids

        for row, pid in enumerate(person_ids):
            p_faces = db.get_faces_for_person(pid)
            members = [
                FaceRecognizer.bytes_to_embedding(f["embedding"])
                for f in p_faces
                if f["embedding"] is not None
            ]
            person_members[pid] = np.stack(members) if members else centroids[row:row + 1]
            for f in p_faces:
                people_in_image[int(f["image_id"])].append(row)

        matches: List[tuple[int, int, float]] = []  # (face id, person id, similarity)
        for face in unknown_faces:
            if not face["embedding"] or face["assign_source"] == "user":
                continue
            emb = FaceRecognizer.bytes_to_embedding(face["embedding"])
            img_id = int(face["image_id"])

            sims = centroids @ emb
            sims[people_in_image[img_id]] = -np.inf  # nobody is in the same photo twice
            best = int(np.argmax(sims))
            best_sim, best_pid = float(sims[best]), person_ids[best]
            if best_sim < min(min_sim, strong_sim):
                continue  # also when everybody is already in this photo
            sims[best] = -np.inf
            second_sim = max(float(sims.max()), -1.0)

            member_sims = person_members[best_pid] @ emb
            top_avg = float(np.sort(member_sims)[-top_k:].mean())

            is_strong = best_sim >= strong_sim and top_avg >= min_top_k
            is_good = (
                best_sim >= min_sim
                and top_avg >= min_top_k
                and (best_sim - second_sim) >= min_margin
            )
            if not (is_strong or is_good):
                continue

            matches.append((int(face["id"]), best_pid, best_sim))
            people_in_image[img_id].append(best)
            person_members[best_pid] = np.vstack([person_members[best_pid], emb])

        # Matching can take a while and the user may be editing meanwhile, so the library is only
        # locked now, and matches that no longer apply are dropped.
        moved_counts: Dict[str, int] = defaultdict(int)
        affected_pids: set[int] = set()
        with db.transaction(immediate=True):
            for face_id, pid, similarity in matches:
                if db.assign_if_still_unassigned(face_id, pid, similarity):
                    moved_counts[labels.get(pid, "Person")] += 1
                    affected_pids.add(pid)
            for pid in affected_pids:
                db.recompute_person_centroid(pid)
            if affected_pids:
                pick_cover_faces(db)

    return dict(moved_counts)


class MoveFaceDialog(QDialog):
    """Select an existing person or create a new person for one or more faces."""

    def __init__(
        self,
        current_person_id: Optional[int],
        data_folder: Path,
        parent: Optional[QWidget] = None,
        face_count: int = 1,
    ) -> None:
        super().__init__(parent)
        self._current_person_id = current_person_id
        self._data_folder = data_folder
        self._face_count = max(1, int(face_count))
        self._target_person_id: Optional[int] = None
        self._create_new_name: Optional[str] = None

        noun = "Face" if self._face_count == 1 else f"{self._face_count} Faces"
        self.setWindowTitle(f"Shift {noun} to Person")
        self.resize(380, 440)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        lbl = QLabel("Choose destination person:")
        lbl.setProperty("role", "sectionTitle")
        layout.addWidget(lbl)

        self._list_widget = QListWidget()
        self._list_widget.setIconSize(QSize(36, 36))
        self._list_widget.itemDoubleClicked.connect(self._on_move_clicked)

        new_item = QListWidgetItem("Create new person...")
        new_item.setData(Qt.ItemDataRole.UserRole, -1)
        self._list_widget.addItem(new_item)

        with Database(self._data_folder / "library.db") as db:
            persons = db.get_all_persons()
            labels = person_label_map(persons)
            for p in persons:
                if p["id"] == self._current_person_id:
                    continue
                count = p["face_count"]
                disp = labels.get(p["id"], p["display_name"])
                item = QListWidgetItem(f"{disp} ({count} photo{'s' if count != 1 else ''})")
                item.setData(Qt.ItemDataRole.UserRole, p["id"])
                if p["cover_face_id"]:
                    c_face = db.get_face_by_id(p["cover_face_id"])
                    if c_face and c_face["thumb_path"] and Path(c_face["thumb_path"]).is_file():
                        pix = QPixmap(c_face["thumb_path"])
                        if not pix.isNull():
                            item.setIcon(QIcon(AvatarLabel._make_circle_pixmap(pix, 36)))
                self._list_widget.addItem(item)

        layout.addWidget(self._list_widget, stretch=1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        move_btn = QPushButton("Shift" if self._face_count > 1 else "Move")
        move_btn.setProperty("variant", "primary")
        move_btn.clicked.connect(self._on_move_clicked)
        btn_row.addWidget(move_btn)
        layout.addLayout(btn_row)

    def _on_move_clicked(self) -> None:
        item = self._list_widget.currentItem()
        if not item:
            return
        val = item.data(Qt.ItemDataRole.UserRole)
        if val == -1:
            name, ok = QInputDialog.getText(self, "New Person", "Name for new person:")
            if ok and name.strip():
                self._create_new_name = name.strip()
                self._target_person_id = -1
                self.accept()
        else:
            self._target_person_id = val
            self.accept()

    def get_result(self) -> tuple[Optional[int], Optional[str]]:
        return self._target_person_id, self._create_new_name


# ======================================================================
# Virtualized Face Grid for Person Detail View
# ======================================================================

class _FaceGridModel(QAbstractListModel):
    def __init__(self, faces: Sequence[Any]) -> None:
        super().__init__()
        self._faces = list(faces)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._faces)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.UserRole:
            return self._faces[index.row()]
        return None


class _FaceGridDelegate(QStyledItemDelegate):
    """Paints rounded face thumbnails with hover, selection ring, and check badge."""

    def __init__(self, view: "SelectableFaceView") -> None:
        super().__init__(view)
        self._view = view
        self._ts = _DETAIL_FACE_SIZE
        self._cols = 5
        self._content_w = 0

    def set_metrics(self, thumb_size: int, cols: int, content_w: int) -> None:
        self._ts = thumb_size
        self._cols = max(1, cols)
        self._content_w = content_w

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        return QSize(self._ts + _DETAIL_GAP, self._ts + _DETAIL_GAP)

    def paint(
        self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        x = option.rect.x()
        y = option.rect.y()
        w = max(1, option.rect.width() - _DETAIL_GAP)
        h = max(1, option.rect.height() - _DETAIL_GAP)
        if self._content_w > x:
            col = index.row() % self._cols
            if col == self._cols - 1:
                w = max(1, min(w + _DETAIL_GAP + 6, self._content_w - x))
        rect = QRect(x, y, w, h)

        face = index.data(Qt.ItemDataRole.UserRole)
        thumb_path = face["thumb_path"] if face is not None else None
        t = get_theme_manager().tokens
        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
        is_hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        multi_active = self._view.selection_mode_active

        path = QPainterPath()
        path.addRoundedRect(rect, 8, 8)
        painter.setClipPath(path)

        pm = self._get_pixmap(thumb_path, rect.size())
        if pm is not None and not pm.isNull():
            painter.drawPixmap(rect, pm)
        else:
            painter.fillRect(rect, QColor(t.bg_hover))

        if is_hovered and not is_selected:
            painter.fillRect(rect, QColor(0, 0, 0, 35))
        if is_selected:
            painter.fillRect(rect, QColor(37, 99, 235, 55))

        painter.setClipping(False)

        if is_selected:
            painter.setPen(QPen(QColor(t.accent), 2))
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 8, 8)

        if is_selected or (is_hovered and multi_active):
            c_rect = QRect(rect.left() + 8, rect.top() + 8, 22, 22)
            painter.setPen(QPen(QColor(t.accent if is_selected else "#ffffff"), 1.5))
            painter.setBrush(QColor(t.accent) if is_selected else QColor(0, 0, 0, 120))
            painter.drawEllipse(c_rect)
            if is_selected:
                check_pm = get_icon_pixmap("check", 13, "#ffffff")
                painter.drawPixmap(c_rect.adjusted(4, 4, -5, -5), check_pm)

        if (option.state & QStyle.StateFlag.State_HasFocus) and not is_selected:
            painter.setPen(QPen(QColor(t.accent), 1))
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 8, 8)

        painter.restore()

    @staticmethod
    def _get_pixmap(thumb_path: Optional[str], target: QSize) -> Optional[QPixmap]:
        if not thumb_path:
            return None
        key = f"face_cell:{target.width()}x{target.height()}:{thumb_path}"
        pm = QPixmapCache.find(key)
        if pm is not None and not pm.isNull():
            return pm

        reader = QImageReader(str(thumb_path))
        reader.setAutoTransform(True)
        src_sz = reader.size()
        if src_sz.isValid() and src_sz.width() > 0 and src_sz.height() > 0:
            reader.setScaledSize(
                src_sz.scaled(target, Qt.AspectRatioMode.KeepAspectRatioByExpanding)
            )
            img = reader.read()
            if img.isNull():
                return None
            cx = max(0, (img.width() - target.width()) // 2)
            cy = max(0, (img.height() - target.height()) // 2)
            cropped = QPixmap.fromImage(img.copy(QRect(cx, cy, target.width(), target.height())))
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


class SelectableFaceView(QListView):
    """Virtualized face grid with optional toggle multi-select mode."""

    face_activated = Signal(object)
    selection_changed = Signal(int)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        open_on_single_click: bool = False,
        open_on_second_click: bool = False,
        thumb_size: int = _DETAIL_FACE_SIZE,
    ) -> None:
        super().__init__(parent)
        self._open_on_single_click = open_on_single_click
        self._open_on_second_click = open_on_second_click
        self.selection_mode_active: bool = False
        self._skip_next_click = False
        self._was_sole_selected_on_press = False
        self._opened_on_click = False

        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setUniformItemSizes(True)
        self.setMovement(QListView.Movement.Static)
        self.setSelectionMode(QListView.SelectionMode.ExtendedSelection)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setSpacing(0)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._delegate = _FaceGridDelegate(self)
        self._delegate.set_metrics(thumb_size, 5, 0)
        self.setItemDelegate(self._delegate)
        self.clicked.connect(self._on_clicked)
        self.doubleClicked.connect(self._on_double_clicked)

    def setModel(self, model) -> None:  # type: ignore[override]
        super().setModel(model)
        if self.selectionModel() is not None:
            self.selectionModel().selectionChanged.connect(self._emit_selection_count)
        self._emit_selection_count()

    def set_selection_mode(self, active: bool) -> None:
        self.selection_mode_active = active
        if not active:
            self.clearSelection()
        self.viewport().update()

    def selected_faces(self) -> list:
        if self.selectionModel() is None:
            return []
        out = []
        for idx in self.selectionModel().selectedIndexes():
            f = idx.data(Qt.ItemDataRole.UserRole)
            if f is not None:
                out.append(f)
        return out

    def select_all_faces(self) -> None:
        m = self.model()
        if m is None or m.rowCount() == 0 or self.selectionModel() is None:
            return
        sel = QItemSelection(m.index(0, 0), m.index(m.rowCount() - 1, 0))
        self.selectionModel().select(sel, self.selectionModel().SelectionFlag.Select)

    def _emit_selection_count(self, *_args) -> None:
        count = len(self.selectionModel().selectedIndexes()) if self.selectionModel() else 0
        self.selection_changed.emit(count)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._skip_next_click = False
        self._was_sole_selected_on_press = False
        self._opened_on_click = False
        if event.button() == Qt.MouseButton.LeftButton:
            mods = event.modifiers() & (
                Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier
            )
            idx = self.indexAt(event.position().toPoint())
            if self.selection_mode_active and not mods:
                if idx.isValid() and self.selectionModel() is not None:
                    self._skip_next_click = True
                    self.selectionModel().select(idx, self.selectionModel().SelectionFlag.Toggle)
                    event.accept()
                    return
            elif not mods and idx.isValid() and self.selectionModel() is not None:
                sel = self.selectionModel().selectedIndexes()
                self._was_sole_selected_on_press = len(sel) == 1 and sel[0] == idx
        super().mousePressEvent(event)

    def _on_clicked(self, index: QModelIndex) -> None:
        if self._skip_next_click:
            self._skip_next_click = False
            return
        if self.selection_mode_active:
            return
        if self._open_on_second_click and self._was_sole_selected_on_press:
            self._was_sole_selected_on_press = False
            self._opened_on_click = True
            face = index.data(Qt.ItemDataRole.UserRole)
            if face is not None:
                self.face_activated.emit(face)
            return
        if not self._open_on_single_click:
            return
        if self.selectionModel() and len(self.selectionModel().selectedIndexes()) > 1:
            return
        face = index.data(Qt.ItemDataRole.UserRole)
        if face is not None:
            self.face_activated.emit(face)

    def _on_double_clicked(self, index: QModelIndex) -> None:
        if self._opened_on_click:
            self._opened_on_click = False
            return
        if self._open_on_single_click or self.selection_mode_active:
            return
        face = index.data(Qt.ItemDataRole.UserRole)
        if face is not None:
            self.face_activated.emit(face)


class PersonDetailPanel(QWidget):
    """Quiet Person Detail view (works inline inside PeoplePanel or standalone)."""

    changed = Signal()
    back_requested = Signal()
    merged = Signal(str, object)
    delete_requested = Signal(int, str)
    export_requested = Signal(int, str)

    def __init__(
        self,
        person_row: Any = None,
        faces: Optional[list] = None,
        data_folder: Optional[Path] = None,
        parent: Optional[QWidget] = None,
        inline_mode: bool = False,
    ) -> None:
        super().__init__(parent)
        self._person = person_row
        self._faces = list(faces or [])
        self._data_folder = data_folder
        self._inline_mode = inline_mode
        self._viewers: list = []

        if not inline_mode and person_row is not None:
            self.setWindowTitle(f"{person_row['display_name']} — Photos")
            self.resize(920, 680)
            self.setMinimumSize(520, 400)

        self._build_ui()
        if self._person is not None:
            self._bind_person(self._person, self._faces)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        margins = (24, 18, 24, 20) if self._inline_mode else (20, 16, 20, 16)
        layout.setContentsMargins(*margins)
        layout.setSpacing(14)

        # Header row
        header = QHBoxLayout()
        header.setSpacing(12)

        if self._inline_mode:
            back_btn = QPushButton("People")
            back_btn.setProperty("variant", "link")
            back_btn.setIcon(get_icon("chevron_left", 15, get_theme_manager().tokens.text_secondary))
            back_btn.setToolTip("Back to People")
            back_btn.clicked.connect(self.back_requested.emit)
            header.addWidget(back_btn)

        self._avatar = AvatarLabel(48)
        header.addWidget(self._avatar)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self._name_lbl = QLabel("")
        self._name_lbl.setProperty("role", "pageTitle")
        title_col.addWidget(self._name_lbl)

        self._name_edit = QLineEdit()
        self._name_edit.setVisible(False)
        self._name_edit.returnPressed.connect(self._commit_inline_rename)
        self._name_edit.installEventFilter(self)
        title_col.addWidget(self._name_edit)

        self._count_lbl = QLabel("")
        self._count_lbl.setProperty("role", "caption")
        title_col.addWidget(self._count_lbl)
        header.addLayout(title_col, stretch=1)

        self._select_btn = QPushButton("Select")
        self._select_btn.setCheckable(True)
        self._select_btn.setToolTip("Select multiple photos to shift to another person")
        self._select_btn.toggled.connect(self._on_select_toggled)
        header.addWidget(self._select_btn)

        self._rename_btn = QPushButton("Rename")
        self._rename_btn.clicked.connect(self._start_inline_rename)
        header.addWidget(self._rename_btn)

        self._merge_btn = QPushButton("Merge")
        self._merge_btn.clicked.connect(self._on_merge_clicked)
        header.addWidget(self._merge_btn)

        self._recheck_btn = QPushButton("Check misplaced")
        self._recheck_btn.setToolTip("Find misplaced photos in this person's album")
        self._recheck_btn.clicked.connect(self._on_recheck_clicked)
        header.addWidget(self._recheck_btn)

        self._delete_btn = QPushButton("Delete")
        self._delete_btn.setToolTip("Delete this person or permanently remove non-face detections")
        self._delete_btn.clicked.connect(self._on_delete_person_clicked)
        header.addWidget(self._delete_btn)

        self._export_btn = QPushButton("Export")
        self._export_btn.setProperty("variant", "primary")
        self._export_btn.clicked.connect(self._on_export_person_clicked)
        header.addWidget(self._export_btn)

        layout.addLayout(header)

        hint = QLabel(
            "Double-click to open full size, right-click to move, or use Select to shift multiple."
        )
        hint.setProperty("role", "caption")
        layout.addWidget(hint)

        # Virtualized face grid with multi-select support
        self._face_view = SelectableFaceView(self, open_on_single_click=False)
        self._face_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._face_view.customContextMenuRequested.connect(self._show_face_menu)
        self._face_view.face_activated.connect(lambda f: self._open_full_photo(f["id"]))
        self._face_view.selection_changed.connect(self._on_face_selection_changed)
        self._face_delegate = self._face_view._delegate
        layout.addWidget(self._face_view, stretch=1)

        # Floating multi-select action bar
        self._action_bar = QFrame(self)
        self._action_bar.setProperty("surface", "toast")
        self._action_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar_lay = QHBoxLayout(self._action_bar)
        bar_lay.setContentsMargins(14, 8, 14, 8)
        bar_lay.setSpacing(8)

        self._sel_count_lbl = QLabel("0 selected")
        self._sel_count_lbl.setProperty("role", "sectionTitle")
        bar_lay.addWidget(self._sel_count_lbl)

        bar_lay.addSpacing(6)

        self._bar_all_btn = QPushButton("Select all")
        self._bar_all_btn.setProperty("variant", "link")
        self._bar_all_btn.clicked.connect(self._face_view.select_all_faces)
        bar_lay.addWidget(self._bar_all_btn)

        self._bar_unassign_btn = QPushButton("Not this person")
        self._bar_unassign_btn.setToolTip("Move selected photos to Unassigned Faces")
        self._bar_unassign_btn.clicked.connect(self._on_bulk_unassign)
        bar_lay.addWidget(self._bar_unassign_btn)

        self._bar_remove_btn = QPushButton("Remove")
        self._bar_remove_btn.setToolTip("Permanently remove selected face detections")
        self._bar_remove_btn.clicked.connect(self._on_bulk_delete)
        bar_lay.addWidget(self._bar_remove_btn)

        self._bar_shift_btn = QPushButton("Shift to person...")
        self._bar_shift_btn.setProperty("variant", "primary")
        self._bar_shift_btn.clicked.connect(self._on_bulk_shift)
        bar_lay.addWidget(self._bar_shift_btn)

        self._bar_clear_btn = QPushButton("Clear")
        self._bar_clear_btn.setProperty("variant", "link")
        self._bar_clear_btn.setProperty("edge", "right")
        self._bar_clear_btn.clicked.connect(self._clear_selection)
        bar_lay.addWidget(self._bar_clear_btn)

        self._action_bar.hide()

    def load_person(self, person_row: Any, faces: list, data_folder: Path) -> None:
        self._data_folder = data_folder
        self._clear_selection()
        self._bind_person(person_row, faces)

    def clear(self) -> None:
        self._clear_selection()
        self._person = None
        self._faces = []
        self._face_view.setModel(None)

    def _bind_person(self, person_row: Any, faces: list) -> None:
        self._person = person_row
        self._faces = list(faces)

        cover_thumb = None
        if self._data_folder and person_row["cover_face_id"]:
            with Database(self._data_folder / "library.db") as db:
                cf = db.get_face_by_id(person_row["cover_face_id"])
                if cf:
                    cover_thumb = cf["thumb_path"]
        elif faces:
            cover_thumb = faces[0]["thumb_path"]

        is_named = bool(person_row["name_is_user_set"])
        display = person_row["display_name"] if is_named else "Name this person"
        self._avatar.set_person(cover_thumb, person_row["display_name"])
        self._name_lbl.setText(display)
        self._name_lbl.setVisible(True)
        self._name_edit.setVisible(False)
        n = len(self._faces)
        self._count_lbl.setText(f"{n} photo{'s' if n != 1 else ''}")

        self._face_view.setModel(_FaceGridModel(self._faces))
        self._sync_face_columns()

    def _sync_face_columns(self) -> None:
        w = self._face_view.width()
        if w <= 0:
            return
        self._face_view.setViewportMargins(0, 0, -(_DETAIL_GAP + 8), 0)
        cols = max(2, (w - 6 + _DETAIL_GAP) // (_DETAIL_FACE_SIZE + _DETAIL_GAP))
        cell_w = max(96, (w - 6 + _DETAIL_GAP) // cols)
        thumb_w = cell_w - _DETAIL_GAP
        self._face_delegate.set_metrics(thumb_w, cols, max(100, w - 6))
        self._face_view.setGridSize(QSize(cell_w, cell_w))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._sync_face_columns()
        if self._action_bar.isVisible():
            self._position_action_bar()

    def _on_select_toggled(self, checked: bool) -> None:
        self._face_view.set_selection_mode(checked)
        self._update_action_bar()

    def _on_face_selection_changed(self, _count: int) -> None:
        self._update_action_bar()

    def _clear_selection(self) -> None:
        self._select_btn.setChecked(False)
        self._face_view.set_selection_mode(False)
        self._action_bar.hide()

    def _update_action_bar(self) -> None:
        sel = self._face_view.selected_faces()
        count = len(sel)
        if count == 0:
            self._action_bar.hide()
            return
        self._sel_count_lbl.setText(f"{count} selected")
        self._bar_all_btn.setVisible(count < len(self._faces))
        self._position_action_bar()
        self._action_bar.show()
        self._action_bar.raise_()

    def _position_action_bar(self) -> None:
        self._action_bar.adjustSize()
        w = min(self.width() - 48, max(380, self._action_bar.sizeHint().width()))
        h = self._action_bar.sizeHint().height()
        self._action_bar.setFixedWidth(w)
        x = max(24, (self.width() - w) // 2)
        y = max(24, self.height() - h - 20)
        self._action_bar.move(x, y)

    def _on_bulk_shift(self) -> None:
        if self._data_folder is None or self._person is None:
            return
        sel = self._face_view.selected_faces()
        if not sel:
            return
        face_ids = [int(f["id"]) for f in sel]
        dialog = MoveFaceDialog(
            self._person["id"], self._data_folder, self, face_count=len(face_ids)
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            target_id, new_name = dialog.get_result()
            moved, dest_name = bulk_reassign_faces(
                self._data_folder, face_ids, target_id, new_name
            )
            if moved > 0:
                self._clear_selection()
                self._reload_data()
                noun = "photo" if moved == 1 else "photos"
                self.merged.emit(f"Shifted {moved} {noun} to \"{dest_name}\".", None)

    def _on_bulk_unassign(self) -> None:
        if self._data_folder is None or self._person is None:
            return
        sel = self._face_view.selected_faces()
        if not sel:
            return
        face_ids = [int(f["id"]) for f in sel]
        moved = bulk_unassign_faces(self._data_folder, face_ids)
        if moved > 0:
            self._clear_selection()
            self._reload_data()
            noun = "photo" if moved == 1 else "photos"
            self.merged.emit(f"Moved {moved} {noun} to Unassigned Faces.", None)

    def _on_bulk_delete(self) -> None:
        if self._data_folder is None or self._person is None:
            return
        sel = self._face_view.selected_faces()
        if not sel:
            return
        self._delete_faces([int(f["id"]) for f in sel])

    def _delete_faces(self, face_ids: Sequence[int]) -> None:
        if self._data_folder is None or not face_ids:
            return
        if not confirm_delete_faces(self, len(face_ids)):
            return
        removed = bulk_delete_faces(self._data_folder, face_ids)
        if removed > 0:
            self._clear_selection()
            self._reload_data()
            noun = "face" if removed == 1 else "faces"
            self.merged.emit(f"Permanently removed {removed} {noun}.", None)

    def eventFilter(self, obj, event) -> bool:
        if obj is self._name_edit:
            if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                self._name_edit.setVisible(False)
                self._name_lbl.setVisible(True)
                return True
            if event.type() == QEvent.Type.FocusOut and self._name_edit.isVisible():
                self._commit_inline_rename()
        return super().eventFilter(obj, event)

    def _start_inline_rename(self) -> None:
        if self._person is None:
            return
        self._name_lbl.setVisible(False)
        self._name_edit.setText(self._person["display_name"])
        self._name_edit.setVisible(True)
        self._name_edit.setFocus()
        self._name_edit.selectAll()

    def _commit_inline_rename(self) -> None:
        if self._person is None or self._data_folder is None:
            return
        new_name = self._name_edit.text().strip()
        self._name_edit.setVisible(False)
        self._name_lbl.setVisible(True)
        if new_name and new_name != self._person["display_name"]:
            with Database(self._data_folder / "library.db") as db:
                db.rename_person(self._person["id"], new_name)
            self._reload_data()

    def _reload_data(self) -> None:
        if self._person is None or self._data_folder is None:
            return
        with Database(self._data_folder / "library.db") as db:
            person = db.get_person_by_id(self._person["id"])
            if not person:
                self.changed.emit()
                if self._inline_mode:
                    self.back_requested.emit()
                else:
                    self.close()
                return
            faces = db.get_faces_for_person(person["id"])
        self._bind_person(person, faces)
        self.changed.emit()

    def _on_face_double_clicked(self, index: QModelIndex) -> None:
        face = index.data(Qt.ItemDataRole.UserRole)
        if face is not None:
            self._open_full_photo(face["id"])

    def _show_face_menu(self, pos) -> None:
        idx = self._face_view.indexAt(pos)
        if not idx.isValid():
            return
        face = idx.data(Qt.ItemDataRole.UserRole)
        if face is None:
            return
        face_id = face["id"]
        selected = self._face_view.selected_faces()
        multi_selected = len(selected) > 1 and any(f["id"] == face_id for f in selected)

        menu = QMenu(self)
        shift_multi_act = None
        unassign_multi_act = None
        delete_multi_act = None
        if multi_selected:
            n = len(selected)
            shift_multi_act = menu.addAction(f"Shift {n} selected to person...")
            unassign_multi_act = menu.addAction(f"Not this person ({n} selected)")
            delete_multi_act = menu.addAction(f"Remove {n} selected faces...")
            menu.addSeparator()

        view_act = menu.addAction("View full photo")
        menu.addSeparator()
        new_act = menu.addAction("Move to new person...")
        move_act = menu.addAction("Move to existing person...")
        menu.addSeparator()
        cover_act = menu.addAction("Set as cover photo")
        unassign_act = menu.addAction("Not this person")
        delete_act = menu.addAction("Remove face permanently...")

        act = menu.exec(self._face_view.viewport().mapToGlobal(pos))
        if shift_multi_act is not None and act == shift_multi_act:
            self._on_bulk_shift()
        elif unassign_multi_act is not None and act == unassign_multi_act:
            self._on_bulk_unassign()
        elif delete_multi_act is not None and act == delete_multi_act:
            self._on_bulk_delete()
        elif act == view_act:
            self._open_full_photo(face_id)
        elif act == new_act:
            self._create_new_person_for_face(face_id)
        elif act == move_act:
            self._reassign_face(face_id)
        elif act == cover_act:
            self._set_cover_face(face_id)
        elif act == unassign_act:
            self._unassign_face(face_id)
        elif act == delete_act:
            self._delete_faces([face_id])

    def _open_full_photo(self, face_id: int) -> None:
        if self._data_folder is None:
            return
        with Database(self._data_folder / "library.db") as db:
            face = db.get_face_by_id(face_id)
            if not face:
                return
            img_row = db.get_image_by_id(face["image_id"])
            if not img_row:
                return
            faces = db.get_faces_for_image(face["image_id"])

        from autosorter.app.photo_viewer import PhotoViewer

        viewer = PhotoViewer(img_row["path"], faces, data_folder=self._data_folder)
        viewer.changed.connect(self._reload_data)
        viewer.show()
        self._viewers.append(viewer)

    def _create_new_person_for_face(self, face_id: int) -> None:
        if self._data_folder is None:
            return
        name, ok = QInputDialog.getText(self, "New Person", "Name for new person:")
        if ok and name.strip():
            with Database(self._data_folder / "library.db") as db:
                db.create_person_for_face(face_id, name.strip())
            self._reload_data()

    def _unassign_face(self, face_id: int) -> None:
        if self._data_folder is None:
            return
        with Database(self._data_folder / "library.db") as db:
            db.unassign_face(face_id)
        self._reload_data()

    def _reassign_face(self, face_id: int) -> None:
        if self._data_folder is None or self._person is None:
            return
        dialog = MoveFaceDialog(self._person["id"], self._data_folder, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            target_id, new_name = dialog.get_result()
            with Database(self._data_folder / "library.db") as db:
                if target_id == -1 and new_name:
                    db.create_person_for_face(face_id, new_name)
                elif target_id and target_id > 0:
                    db.reassign_face(face_id, target_id)
            self._reload_data()

    def _set_cover_face(self, face_id: int) -> None:
        if self._data_folder is None or self._person is None:
            return
        with Database(self._data_folder / "library.db") as db:
            db.update_person_cover(self._person["id"], face_id, user_set=True)
        self._reload_data()

    def _on_merge_clicked(self) -> None:
        if self._data_folder is None or self._person is None:
            return
        dialog = MergePersonDialog(
            self._person["id"], self._person["display_name"], self._data_folder, self
        )
        if dialog.exec() == QDialog.DialogCode.Accepted:
            target_id = dialog.get_selected_target_id()
            if target_id:
                src_name, dst_name, undo_fn = _merge_with_undo(
                    self._data_folder, self._person["id"], target_id
                )
                self.changed.emit()
                self.merged.emit(f"Merged \"{src_name}\" into \"{dst_name}\".", undo_fn)
                if self._inline_mode:
                    self.back_requested.emit()
                else:
                    self.close()

    def _on_recheck_clicked(self) -> None:
        if self._data_folder is None or self._person is None:
            return
        from autosorter.core.cluster import clean_up_person_album

        with Database(self._data_folder / "library.db") as db:
            summary = clean_up_person_album(db, self._person["id"])
        if not summary:
            QMessageBox.information(
                self, "Checked", f"All photos in {self._person['display_name']} match."
            )
            return
        lines = [f"Moved {cnt} photo(s) to {name}" for name, cnt in summary.items()]
        QMessageBox.information(self, "Misplaced Photos Moved", "\n".join(lines))
        self._reload_data()

    def _on_export_person_clicked(self) -> None:
        if self._person is not None:
            self.export_requested.emit(int(self._person["id"]), str(self._person["display_name"]))

    def set_exporting(self, exporting: bool) -> None:
        self._export_btn.setEnabled(not exporting)
        self._export_btn.setText("Exporting..." if exporting else "Export")

    def _on_delete_person_clicked(self) -> None:
        if self._person is None:
            return
        self.delete_requested.emit(int(self._person["id"]), str(self._person["display_name"]))


# ======================================================================
# Borderless Person Card for People Grid
# ======================================================================

class PersonCard(QFrame):
    """Borderless circular avatar tile with hover actions, context menu, and inline rename."""

    renamed = Signal(int, str)
    clicked = Signal(int)
    merge_requested = Signal(int, str)
    hide_requested = Signal(int, str)
    unhide_requested = Signal(int, str)
    delete_requested = Signal(int, str)

    def __init__(
        self,
        person_row: Any,
        cover_thumb_path: Optional[str],
        is_hidden: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._person_id = person_row["id"]
        self._display_name = person_row["display_name"]
        self._is_named = bool(person_row["name_is_user_set"])
        self._face_count = person_row["face_count"]
        self._cover_thumb_path = cover_thumb_path
        self._is_hidden = is_hidden

        self.setProperty("interactive", "subtle")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._show_context_menu)
        self.setFixedWidth(_PERSON_CELL_W)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Minimum)

        self._build_ui()
        connect_theme_changed(self, "_on_theme_changed")
        self._on_theme_changed(get_theme_manager().tokens)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 8, 8)
        layout.setSpacing(5)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        # Hover action buttons row (fixed height so avatar never shifts on hover)
        actions_holder = QWidget()
        actions_holder.setFixedHeight(22)
        actions_row = QHBoxLayout(actions_holder)
        actions_row.setContentsMargins(0, 0, 0, 0)
        actions_row.setSpacing(2)
        actions_row.addStretch(1)

        self._rename_btn = QPushButton()
        self._rename_btn.setProperty("variant", "icon")
        self._rename_btn.setFixedSize(22, 22)
        self._rename_btn.setToolTip("Rename")
        self._rename_btn.clicked.connect(self._start_rename)
        actions_row.addWidget(self._rename_btn)

        self._merge_btn = QPushButton()
        self._merge_btn.setProperty("variant", "icon")
        self._merge_btn.setFixedSize(22, 22)
        self._merge_btn.setToolTip("Merge")
        self._merge_btn.clicked.connect(
            lambda: self.merge_requested.emit(self._person_id, self._display_name)
        )
        actions_row.addWidget(self._merge_btn)

        self._hide_btn = QPushButton()
        self._hide_btn.setProperty("variant", "icon")
        self._hide_btn.setFixedSize(22, 22)
        self._hide_btn.setToolTip("Unhide" if self._is_hidden else "Hide")
        self._hide_btn.clicked.connect(self._on_hide_btn)
        actions_row.addWidget(self._hide_btn)

        self._action_btns = [self._rename_btn, self._merge_btn, self._hide_btn]
        for b in self._action_btns:
            b.setVisible(False)
        layout.addWidget(actions_holder)

        # Circular avatar flush left with People title
        self._avatar = AvatarLabel(_PERSON_AVATAR_SIZE)
        self._avatar.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._avatar.set_person(self._cover_thumb_path, self._display_name)
        layout.addWidget(self._avatar, alignment=Qt.AlignmentFlag.AlignLeft)

        # Name label or "Name this person" (same 13 px size & baseline, secondary color)
        shown_text = self._display_name if self._is_named else "Name this person"
        self._name_label = ElidedLabel(shown_text, Qt.TextElideMode.ElideRight)
        self._name_label.setFixedWidth(_PERSON_CELL_W - 8)
        self._name_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        if self._is_named:
            self._name_label.setStyleSheet("font-size: 13px; font-weight: 500;")
        else:
            self._name_label.setProperty("role", "secondary")
        self._name_label.setToolTip(
            self._display_name if self._is_named else f"{self._display_name} — click rename to name"
        )
        layout.addWidget(self._name_label, alignment=Qt.AlignmentFlag.AlignLeft)

        # Inline name editor
        self._name_edit = QLineEdit(self._display_name)
        self._name_edit.setFixedWidth(_PERSON_CELL_W - 8)
        self._name_edit.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._name_edit.setVisible(False)
        self._name_edit.returnPressed.connect(self._finish_rename)
        self._name_edit.installEventFilter(self)
        layout.addWidget(self._name_edit, alignment=Qt.AlignmentFlag.AlignLeft)

        # Photo count
        count_text = f"{self._face_count} photo{'s' if self._face_count != 1 else ''}"
        if self._is_hidden:
            count_text = f"{count_text} · hidden"
        self._count_label = QLabel(count_text)
        self._count_label.setFixedWidth(_PERSON_CELL_W - 8)
        self._count_label.setProperty("role", "caption")
        self._count_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._count_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(self._count_label, alignment=Qt.AlignmentFlag.AlignLeft)

    def _on_hide_btn(self) -> None:
        if self._is_hidden:
            self.unhide_requested.emit(self._person_id, self._display_name)
        else:
            self.hide_requested.emit(self._person_id, self._display_name)

    def set_hovered(self, hovered: bool) -> None:
        self.setProperty("hovered", hovered)
        self.style().unpolish(self)
        self.style().polish(self)
        for b in self._action_btns:
            b.setVisible(hovered)

    def enterEvent(self, event) -> None:
        for b in self._action_btns:
            b.setVisible(True)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        for b in self._action_btns:
            b.setVisible(False)
        super().leaveEvent(event)

    def eventFilter(self, obj, event) -> bool:
        if obj is self._name_edit:
            if event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                self._name_edit.setVisible(False)
                self._name_label.setVisible(True)
                return True
            if event.type() == QEvent.Type.FocusOut and self._name_edit.isVisible():
                self._finish_rename()
        return super().eventFilter(obj, event)

    def _start_rename(self) -> None:
        self._name_label.setVisible(False)
        self._name_edit.setText(self._display_name if self._is_named else "")
        self._name_edit.setPlaceholderText("Enter name")
        self._name_edit.setVisible(True)
        self._name_edit.setFocus()
        self._name_edit.selectAll()

    def _finish_rename(self) -> None:
        new_name = self._name_edit.text().strip()
        self._name_edit.setVisible(False)
        self._name_label.setVisible(True)
        if not new_name:
            return
        self._display_name = new_name
        self._is_named = True
        self._name_label.setStyleSheet("font-size: 13px; font-weight: 500;")
        self._name_label.setText(new_name)
        self._avatar.set_person(self._cover_thumb_path, new_name)
        self.renamed.emit(self._person_id, new_name)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            pos = event.pos()
            if not any(b.isVisible() and b.geometry().contains(pos) for b in self._action_btns):
                self.clicked.emit(self._person_id)
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._start_rename()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit(self._person_id)
            return
        if event.key() == Qt.Key.Key_F2:
            self._start_rename()
            return
        super().keyPressEvent(event)

    def _show_context_menu(self, pos) -> None:
        menu = QMenu(self)
        open_act = menu.addAction("Open photos")
        rename_act = menu.addAction("Rename")
        merge_act = menu.addAction("Merge with...")
        hide_act = menu.addAction("Unhide person" if self._is_hidden else "Hide person")
        menu.addSeparator()
        del_act = menu.addAction("Delete person")

        act = menu.exec(self.mapToGlobal(pos))
        if act == open_act:
            self.clicked.emit(self._person_id)
        elif act == rename_act:
            self._start_rename()
        elif act == merge_act:
            self.merge_requested.emit(self._person_id, self._display_name)
        elif act == hide_act:
            self._on_hide_btn()
        elif act == del_act:
            self.delete_requested.emit(self._person_id, self._display_name)

    def _on_theme_changed(self, t: ThemeTokens) -> None:
        self._rename_btn.setIcon(get_icon("edit", 14, t.text_secondary))
        self._merge_btn.setIcon(get_icon("merge", 14, t.text_secondary))
        self._hide_btn.setIcon(
            get_icon("eye" if self._is_hidden else "eye_off", 14, t.text_secondary)
        )


# ======================================================================
# Main People Panel (Grid + Inline Detail View)
# ======================================================================

class PeoplePanel(QWidget):
    """People page with borderless avatar grid, inline rename, merge, hide+undo, and detail view."""

    def __init__(
        self,
        data_folder: Optional[Path] = None,
        parent: Optional[QWidget] = None,
        main_window: Optional["MainWindow"] = None,
    ) -> None:
        super().__init__(parent)
        self._data_folder = data_folder
        self._mw = main_window
        self._cards: List[PersonCard] = []
        self._show_hidden = False
        self._last_cols = 0
        self._restore_person_id: Optional[int] = None
        self._export_worker: Optional[ExportWorker] = None

        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._stack = QStackedWidget()
        outer.addWidget(self._stack, stretch=1)

        # Page 0: People grid
        grid_page = QWidget()
        layout = QVBoxLayout(grid_page)
        layout.setContentsMargins(24, 18, 24, 20)
        layout.setSpacing(14)

        self._header = PageHeader("People", "0 people")
        self._count_lbl = self._header.count_lbl

        self._hidden_toggle_btn = QPushButton("")
        self._hidden_toggle_btn.setProperty("variant", "link")
        self._hidden_toggle_btn.setProperty("edge", "right")
        self._hidden_toggle_btn.setVisible(False)
        self._hidden_toggle_btn.clicked.connect(self._toggle_show_hidden)
        self._header.add_action(self._hidden_toggle_btn)

        layout.addWidget(self._header)

        self._empty = EmptyStateWidget(
            "No people grouped yet. Scan your photo folder to detect and group faces.",
            "Go to Home",
        )
        self._empty.action_triggered.connect(
            lambda: self._mw.navigate_to("home") if self._mw else None
        )
        layout.addWidget(self._empty, stretch=1)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._grid_container = QWidget()
        self._grid_layout = QGridLayout(self._grid_container)
        self._grid_layout.setContentsMargins(0, 0, 0, 0)
        self._grid_layout.setHorizontalSpacing(14)
        self._grid_layout.setVerticalSpacing(14)
        self._grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._scroll.setWidget(self._grid_container)
        layout.addWidget(self._scroll, stretch=1)

        self._stack.addWidget(grid_page)

        # Page 1: Inline Person Detail view
        self._detail_view = PersonDetailPanel(inline_mode=True)
        self._detail_view.back_requested.connect(self._show_grid_view)
        self._detail_view.changed.connect(self._on_detail_changed)
        self._detail_view.merged.connect(self._show_merge_toast)
        self._detail_view.delete_requested.connect(self._on_delete_requested)
        self._detail_view.export_requested.connect(self._on_export_requested)
        self._stack.addWidget(self._detail_view)

    def set_data_folder(self, data_folder: Optional[Path]) -> None:
        self._data_folder = data_folder
        self._show_grid_view()

    def on_folder_changed(self) -> None:
        self._data_folder = self._mw.data_folder if self._mw else None
        self._show_hidden = False
        self._restore_person_id = None
        self._detail_view.clear()
        self._show_grid_view()
        self.refresh()

    def on_hide(self) -> None:
        # Remember which person was open so revisiting the page restores it
        # (memory is still freed by clearing the cards and the face grid model).
        person = self._detail_view._person
        if self._stack.currentWidget() is self._detail_view and person is not None:
            self._restore_person_id = int(person["id"])
        else:
            self._restore_person_id = None
        self._clear_cards()
        self._detail_view.clear()

    def refresh(self) -> None:
        if self._mw is not None:
            self._data_folder = self._mw.data_folder
        self.load_persons()
        restore_id = getattr(self, "_restore_person_id", None)
        self._restore_person_id = None
        if self._stack.currentWidget() is self._detail_view:
            if restore_id is None and self._detail_view._person is not None:
                restore_id = int(self._detail_view._person["id"])
            if restore_id is None or not self.open_person(restore_id):
                self._show_grid_view()

    def open_person(self, person_id: int) -> bool:
        if self._data_folder is None or not (self._data_folder / "library.db").is_file():
            return False
        with Database(self._data_folder / "library.db") as db:
            person = db.get_person_by_id(person_id)
            if not person:
                return False
            faces = db.get_faces_for_person(person_id)
        self._detail_view.load_person(person, faces, self._data_folder)
        self._stack.setCurrentWidget(self._detail_view)
        return True

    def _show_grid_view(self) -> None:
        self._stack.setCurrentIndex(0)

    def _on_detail_changed(self) -> None:
        self.load_persons()
        if self._mw is not None:
            self._mw._update_library_summary()

    def _toggle_show_hidden(self) -> None:
        self._show_hidden = not self._show_hidden
        self.load_persons()

    def load_persons(self) -> None:
        self._clear_cards()
        if self._data_folder is None or not (self._data_folder / "library.db").is_file():
            self._count_lbl.setText("0 people")
            self._hidden_toggle_btn.setVisible(False)
            self._empty.setVisible(True)
            self._scroll.setVisible(False)
            return

        store = self._mw.collections_store if self._mw else None
        try:
            with Database(self._data_folder / "library.db") as db:
                all_persons = db.get_all_persons()
                face_ids_map: Dict[int, set] = (
                    db.get_person_face_ids_map()
                    if store is not None and store.list_hidden_people()
                    else {}
                )

                if store is not None:
                    visible_persons, hidden_cnt = store.filter_visible_persons(
                        all_persons, face_ids_map or None
                    )
                else:
                    visible_persons, hidden_cnt = list(all_persons), 0

                display_list = list(all_persons) if self._show_hidden else visible_persons

                if not display_list:
                    self._count_lbl.setText("0 people")
                    self._hidden_toggle_btn.setVisible(hidden_cnt > 0)
                    if hidden_cnt > 0:
                        self._hidden_toggle_btn.setText(f"Show hidden ({hidden_cnt})")
                    self._empty.setVisible(True)
                    self._scroll.setVisible(False)
                    return

                self._empty.setVisible(False)
                self._scroll.setVisible(True)
                n = len(visible_persons)
                self._count_lbl.setText(f"{n} {'person' if n == 1 else 'people'}")

                if hidden_cnt > 0:
                    self._hidden_toggle_btn.setVisible(True)
                    self._hidden_toggle_btn.setText(
                        "Hide hidden" if self._show_hidden else f"Show hidden ({hidden_cnt})"
                    )
                else:
                    self._hidden_toggle_btn.setVisible(False)
                    self._show_hidden = False

                for p in display_list:
                    cover_thumb = None
                    if p["cover_face_id"]:
                        cf = db.get_face_by_id(p["cover_face_id"])
                        if cf:
                            cover_thumb = cf["thumb_path"]
                    is_hid = bool(
                        store is not None
                        and store.is_person_hidden(p["id"], face_ids_map.get(p["id"]))
                    )
                    card = PersonCard(p, cover_thumb, is_hidden=is_hid)
                    card.renamed.connect(self._on_person_renamed)
                    card.clicked.connect(self.open_person)
                    card.merge_requested.connect(self._on_merge_requested)
                    card.hide_requested.connect(self._on_hide_requested)
                    card.unhide_requested.connect(self._on_unhide_requested)
                    card.delete_requested.connect(self._on_delete_requested)
                    self._cards.append(card)
        except Exception:
            log.exception("Failed loading People grid")

        self._relayout_cards(force=True)

    def _relayout_cards(self, force: bool = False) -> None:
        if not self._cards:
            return
        avail = max(240, self._scroll.viewport().width())
        cols = max(2, (avail + 14) // (_PERSON_CELL_W + 14))
        # Avoid leaving a single orphan person alone on the last row
        if len(self._cards) > cols and len(self._cards) % cols == 1 and cols > 2:
            cols -= 1
        if cols == self._last_cols and not force:
            return
        self._last_cols = cols
        while self._grid_layout.count():
            self._grid_layout.takeAt(0)
        for i, card in enumerate(self._cards):
            self._grid_layout.addWidget(card, i // cols, i % cols)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._relayout_cards()

    def _clear_cards(self) -> None:
        self._cards.clear()
        self._last_cols = 0
        while self._grid_layout.count():
            item = self._grid_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _on_person_renamed(self, person_id: int, new_name: str) -> None:
        if self._data_folder is None:
            return
        with Database(self._data_folder / "library.db") as db:
            db.rename_person(person_id, new_name)
        if self._mw:
            self._mw.show_toast(f"Renamed to \"{new_name}\".")

    def _show_merge_toast(self, message: str, undo_fn) -> None:
        if self._mw is None:
            return
        if undo_fn is None:
            self._mw.show_toast(message)
            return

        def _undo() -> None:
            undo_fn()
            self.load_persons()
            self._mw._update_library_summary()

        self._mw.show_toast(message, undo_callback=_undo)

    def _on_merge_requested(self, person_id: int, display_name: str) -> None:
        if self._data_folder is None:
            return
        dialog = MergePersonDialog(person_id, display_name, self._data_folder, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            target_id = dialog.get_selected_target_id()
            if target_id:
                src_name, dst_name, undo_fn = _merge_with_undo(
                    self._data_folder, person_id, target_id
                )
                self.load_persons()
                if self._mw:
                    self._mw._update_library_summary()
                    self._show_merge_toast(
                        f"Merged \"{src_name}\" into \"{dst_name}\".", undo_fn
                    )

    def _on_hide_requested(self, person_id: int, display_name: str) -> None:
        if self._data_folder is None or self._mw is None:
            return
        with Database(self._data_folder / "library.db") as db:
            fids = [f["id"] for f in db.get_faces_for_person(person_id)]
        store = self._mw.collections_store
        store.hide_person(person_id, display_name, face_ids=fids)
        self.load_persons()
        self._mw._update_library_summary()

        def _undo() -> None:
            store.unhide_person(person_id)
            self.load_persons()
            self._mw._update_library_summary()

        self._mw.show_toast(f"Hid \"{display_name}\".", undo_callback=_undo)

    def _on_unhide_requested(self, person_id: int, display_name: str) -> None:
        if self._mw is None:
            return
        self._mw.collections_store.unhide_person(person_id)
        self.load_persons()
        self._mw._update_library_summary()
        self._mw.show_toast(f"Restored \"{display_name}\".")

    # ------------------------------------------------------------------
    # Export one person (in the background)
    # ------------------------------------------------------------------

    def _on_export_requested(self, person_id: int, display_name: str) -> None:
        if self._data_folder is None or self._mw is None or self._export_worker is not None:
            return
        folder = self._mw.pick_export_folder(f"Export photos of {display_name}")
        if folder is None:
            return
        self._detail_view.set_exporting(True)
        self._export_worker = ExportWorker(
            self._data_folder,
            folder,
            person_ids=[person_id],
            include_group=False,
            include_unknown=False,
            include_docs=False,
        )
        self._export_worker.finished.connect(
            lambda result: self._on_export_finished(result, display_name, folder)
        )
        self._export_worker.error.connect(self._on_export_error)
        self._export_worker.start()

    def _on_export_finished(self, result: dict, name: str, folder: Path) -> None:
        self._release_export_worker()
        if result["cancelled"]:
            return
        in_folder = result["files_copied"] + result["files_skipped"]
        failed = result["files_failed"]
        if failed:
            self._mw.show_toast(
                f"{failed:,} of {in_folder + failed:,} photos of {name} could not be copied. "
                "Close any program using them, then export again.",
                kind="error",
                duration_ms=8000,
            )
            return
        self._mw.show_toast(
            f"{in_folder:,} photo{'' if in_folder == 1 else 's'} of {name} saved to "
            f"\"{folder.name}\".",
            duration_ms=6000,
            undo_callback=lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))),
            action_text="Open folder",
        )

    def _on_export_error(self, message: str) -> None:
        self._release_export_worker()
        self._mw.show_toast(friendly_export_error(message), kind="error", duration_ms=6000)

    def _release_export_worker(self) -> None:
        # Both signals are emitted as the very last step of run(), so this wait is brief
        worker, self._export_worker = self._export_worker, None
        worker.wait()
        worker.deleteLater()
        self._detail_view.set_exporting(False)

    def stop_export(self, timeout_ms: int = 5000) -> None:
        """Cancel a running export. If a large file keeps it busy, the window waits for it."""
        if self._export_worker is not None:
            self._export_worker.cancel()
            self._export_worker.wait(timeout_ms)

    def _on_delete_requested(self, person_id: int, display_name: str) -> None:
        if self._data_folder is None:
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Delete Person")
        box.setText(f"How would you like to delete \"{display_name}\"?")
        box.setInformativeText(
            "• Remove detections permanently — best for non-faces (pets, objects) or people you "
            "never want grouped again. Original photo files are never modified.\n"
            "• Unassign faces only — deletes this person card and leaves its faces in Unassigned Faces."
        )
        remove_btn = box.addButton(
            "Remove detections permanently", QMessageBox.ButtonRole.AcceptRole
        )
        unassign_btn = box.addButton(
            "Unassign faces only", QMessageBox.ButtonRole.DestructiveRole
        )
        cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(remove_btn)
        box.exec()
        clicked = box.clickedButton()
        if clicked == cancel_btn or clicked is None:
            return

        if clicked == remove_btn:
            with Database(self._data_folder / "library.db") as db:
                fids = [int(f["id"]) for f in db.get_faces_for_person(person_id)]
            if fids:
                bulk_delete_faces(self._data_folder, fids)
            with Database(self._data_folder / "library.db") as db:
                if db.get_person_by_id(person_id) is not None:
                    db.delete_person(person_id)
            toast_msg = f"Permanently removed \"{display_name}\"."
        elif clicked == unassign_btn:
            with Database(self._data_folder / "library.db") as db:
                db.delete_person(person_id)
            toast_msg = f"Deleted \"{display_name}\" (faces moved to Unassigned)."
        else:
            return

        if self._mw is not None:
            self._mw.collections_store.unhide_person(person_id)
        if (
            self._stack.currentWidget() is self._detail_view
            and self._detail_view._person is not None
            and int(self._detail_view._person["id"]) == int(person_id)
        ):
            self._detail_view.clear()
            self._show_grid_view()
        self.load_persons()
        if self._mw:
            self._mw._update_library_summary()
            self._mw.show_toast(toast_msg)
