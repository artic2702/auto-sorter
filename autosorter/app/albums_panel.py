"""
Albums page — Smart albums (Group Photos, Unassigned Faces, Text & Documents)
+ user-created custom albums, with an inline virtualized Album Detail view.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from PySide6.QtCore import QAbstractListModel, QModelIndex, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPainterPath, QPixmap, QPixmapCache
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from autosorter.app.icons import get_icon, get_icon_pixmap
from autosorter.app.people_panel import (
    MoveFaceDialog,
    SelectableFaceView,
    bulk_delete_faces,
    bulk_reassign_faces,
    confirm_delete_faces,
    recheck_unassigned_faces,
)
from autosorter.app.photo_grid import GRID_THUMB_SIZE, PhotoGridModel, PhotoGridView
from autosorter.app.theme import ThemeTokens, get_theme_manager
from autosorter.app.widgets import ElidedLabel, EmptyStateWidget, PageHeader
from autosorter.core.db import Database

if TYPE_CHECKING:
    from autosorter.app.main_window import MainWindow

log = logging.getLogger(__name__)

_ALBUM_TILE_W = 172
_ALBUM_THUMB_W = 160
_ALBUM_THUMB_H = 120


# ======================================================================
# ExportOptionsDialog (kept compatible, calm theme)
# ======================================================================

class ExportOptionsDialog(QDialog):
    """Dialog for configuring selective export options."""

    def __init__(self, data_folder: Optional[Path] = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export Library")
        self.setMinimumWidth(440)
        self._data_folder = data_folder
        self._persons: list = []
        self.export_path: Optional[Path] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        desc = QLabel(
            "Copy photos into organized folders. Original photos are never modified."
        )
        desc.setProperty("role", "secondary")
        desc.setWordWrap(True)
        layout.addWidget(desc)

        hdr1 = QLabel("People")
        hdr1.setProperty("role", "sectionTitle")
        layout.addWidget(hdr1)

        self._rb_all_people = QRadioButton("All people")
        self._rb_all_people.setChecked(True)
        self._rb_selected_people = QRadioButton("Selected people only")
        grp = QButtonGroup(self)
        grp.addButton(self._rb_all_people)
        grp.addButton(self._rb_selected_people)
        layout.addWidget(self._rb_all_people)
        layout.addWidget(self._rb_selected_people)

        self._people_list_container = QWidget()
        list_layout = QVBoxLayout(self._people_list_container)
        list_layout.setContentsMargins(20, 2, 0, 4)
        list_layout.setSpacing(6)

        sel_row = QHBoxLayout()
        sel_all = QPushButton("Select all")
        sel_all.setProperty("variant", "link")
        sel_all.clicked.connect(self._select_all_people)
        sel_row.addWidget(sel_all)
        desel_all = QPushButton("Deselect all")
        desel_all.setProperty("variant", "link")
        desel_all.clicked.connect(self._deselect_all_people)
        sel_row.addWidget(desel_all)
        sel_row.addStretch(1)
        list_layout.addLayout(sel_row)

        self._people_list = QListWidget()
        self._people_list.setMaximumHeight(140)
        self._people_list.itemChanged.connect(lambda _: self._update_ok_button())
        list_layout.addWidget(self._people_list)
        layout.addWidget(self._people_list_container)
        self._people_list_container.setVisible(False)

        self._rb_selected_people.toggled.connect(self._on_people_toggle)
        self._load_persons()

        hdr2 = QLabel("Smart albums")
        hdr2.setProperty("role", "sectionTitle")
        layout.addWidget(hdr2)

        self.cb_group = QCheckBox("Group Photos")
        self.cb_group.setChecked(True)
        layout.addWidget(self.cb_group)

        self.cb_unknown = QCheckBox("Unassigned Faces")
        self.cb_unknown.setChecked(False)
        layout.addWidget(self.cb_unknown)

        self.cb_docs = QCheckBox("Text & Documents")
        self.cb_docs.setChecked(True)
        layout.addWidget(self.cb_docs)

        dest_row = QHBoxLayout()
        dest_row.addWidget(QLabel("Destination:"))
        self._dest_label = ElidedLabel("(not selected)", Qt.TextElideMode.ElideMiddle)
        self._dest_label.setProperty("role", "caption")
        dest_row.addWidget(self._dest_label, stretch=1)
        browse_btn = QPushButton("Browse")
        browse_btn.clicked.connect(self._pick_dest)
        dest_row.addWidget(browse_btn)
        layout.addLayout(dest_row)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        self._ok_btn = QPushButton("Export")
        self._ok_btn.setProperty("variant", "primary")
        self._ok_btn.setEnabled(False)
        self._ok_btn.clicked.connect(self._on_ok_clicked)
        btn_row.addWidget(self._ok_btn)
        layout.addLayout(btn_row)

    def _load_persons(self) -> None:
        if self._data_folder is None:
            return
        db_path = self._data_folder / "library.db"
        if not db_path.is_file():
            return
        try:
            with Database(db_path) as db:
                self._persons = db.get_all_persons()
        except Exception:
            return
        self._rb_all_people.setText(f"All people ({len(self._persons)})")
        self._people_list.clear()
        for p in self._persons:
            cnt = p["face_count"]
            item = QListWidgetItem(f"{p['display_name']} ({cnt})")
            item.setData(Qt.ItemDataRole.UserRole, p["id"])
            item.setCheckState(Qt.CheckState.Checked)
            self._people_list.addItem(item)

    def _on_people_toggle(self) -> None:
        self._people_list_container.setVisible(self._rb_selected_people.isChecked())
        self._update_ok_button()

    def _select_all_people(self) -> None:
        for i in range(self._people_list.count()):
            self._people_list.item(i).setCheckState(Qt.CheckState.Checked)
        self._update_ok_button()

    def _deselect_all_people(self) -> None:
        for i in range(self._people_list.count()):
            self._people_list.item(i).setCheckState(Qt.CheckState.Unchecked)
        self._update_ok_button()

    def selected_person_ids(self) -> Optional[list]:
        if self._rb_all_people.isChecked():
            return None
        return [
            self._people_list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self._people_list.count())
            if self._people_list.item(i).checkState() == Qt.CheckState.Checked
        ]

    def _update_ok_button(self) -> None:
        has_dest = self.export_path is not None
        if self._rb_selected_people.isChecked():
            has_people = any(
                self._people_list.item(i).checkState() == Qt.CheckState.Checked
                for i in range(self._people_list.count())
            )
            self._ok_btn.setEnabled(has_dest and has_people)
        else:
            self._ok_btn.setEnabled(has_dest)

    def _pick_dest(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose export destination")
        if folder:
            self.export_path = Path(folder)
            self._dest_label.setText(folder)
            self._update_ok_button()

    def _on_ok_clicked(self) -> None:
        if self._rb_selected_people.isChecked() and not self.selected_person_ids():
            QMessageBox.warning(self, "No People Selected", "Select at least one person.")
            return
        self.accept()


# ======================================================================
# Borderless Album Tile (Smart & Custom)
# ======================================================================

class _AlbumTile(QFrame):
    """Quiet album tile: 8 px rounded cover thumbnail, title, count, optional hover actions."""

    clicked = Signal(str, str)          # (kind, key)
    rename_requested = Signal(str, str) # (album_id, current_name)
    delete_requested = Signal(str, str) # (album_id, current_name)

    def __init__(
        self,
        kind: str,
        key: str,
        title: str,
        count: int,
        cover_path: Optional[str],
        fallback_icon: str = "albums",
        editable: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._kind = kind
        self._key = key
        self._title = title
        self._cover_path = cover_path
        self._fallback_icon = fallback_icon
        self._editable = editable

        self.setProperty("interactive", "subtle")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setFixedWidth(_ALBUM_TILE_W)
        if editable:
            self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            self.customContextMenuRequested.connect(self._show_menu)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 8)
        layout.setSpacing(6)
        layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        # Cover thumbnail container (fixed size, 8 px rounded)
        self._cover_lbl = QLabel()
        self._cover_lbl.setFixedSize(_ALBUM_THUMB_W, _ALBUM_THUMB_H)
        self._cover_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._cover_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(self._cover_lbl)

        # Title row + optional hover rename/delete buttons
        title_row = QHBoxLayout()
        title_row.setContentsMargins(0, 0, 0, 0)
        title_row.setSpacing(2)

        self._title_lbl = ElidedLabel(title, Qt.TextElideMode.ElideRight)
        self._title_lbl.setStyleSheet("font-size: 13px; font-weight: 500;")
        self._title_lbl.setToolTip(title)
        title_row.addWidget(self._title_lbl, stretch=1)

        self._action_btns: List[QPushButton] = []
        if editable:
            self._rename_btn = QPushButton()
            self._rename_btn.setProperty("variant", "icon")
            self._rename_btn.setFixedSize(22, 22)
            self._rename_btn.setToolTip("Rename album")
            self._rename_btn.clicked.connect(
                lambda: self.rename_requested.emit(self._key, self._title)
            )
            title_row.addWidget(self._rename_btn)

            self._del_btn = QPushButton()
            self._del_btn.setProperty("variant", "icon")
            self._del_btn.setFixedSize(22, 22)
            self._del_btn.setToolTip("Delete album")
            self._del_btn.clicked.connect(
                lambda: self.delete_requested.emit(self._key, self._title)
            )
            title_row.addWidget(self._del_btn)
            self._action_btns = [self._rename_btn, self._del_btn]
            for b in self._action_btns:
                sp = b.sizePolicy()
                sp.setRetainSizeWhenHidden(True)
                b.setSizePolicy(sp)
                b.setVisible(False)

        layout.addLayout(title_row)

        noun = "face" if key == "unknown" else "photo"
        self._count_lbl = QLabel(f"{count:,} {noun}{'' if count == 1 else 's'}")
        self._count_lbl.setProperty("role", "caption")
        self._count_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(self._count_lbl)

        get_theme_manager().theme_changed.connect(self._on_theme_changed)
        self._on_theme_changed(get_theme_manager().tokens)

    def _on_theme_changed(self, t: ThemeTokens) -> None:
        self._load_cover(t)
        if self._editable:
            self._rename_btn.setIcon(get_icon("edit", 13, t.text_secondary))
            self._del_btn.setIcon(get_icon("trash", 13, t.text_secondary))

    def _load_cover(self, t: ThemeTokens) -> None:
        if self._cover_path and Path(self._cover_path).is_file():
            key = f"album_cover:{_ALBUM_THUMB_W}x{_ALBUM_THUMB_H}:{self._cover_path}"
            pm = QPixmapCache.find(key)
            if pm is None or pm.isNull():
                raw = QPixmap(self._cover_path)
                if not raw.isNull():
                    scaled = raw.scaled(
                        _ALBUM_THUMB_W,
                        _ALBUM_THUMB_H,
                        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                    cx = max(0, (scaled.width() - _ALBUM_THUMB_W) // 2)
                    cy = max(0, (scaled.height() - _ALBUM_THUMB_H) // 2)
                    cropped = scaled.copy(cx, cy, _ALBUM_THUMB_W, _ALBUM_THUMB_H)
                    pm = QPixmap(_ALBUM_THUMB_W, _ALBUM_THUMB_H)
                    pm.fill(Qt.GlobalColor.transparent)
                    p = QPainter(pm)
                    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                    path = QPainterPath()
                    path.addRoundedRect(0, 0, _ALBUM_THUMB_W, _ALBUM_THUMB_H, 8, 8)
                    p.setClipPath(path)
                    p.drawPixmap(0, 0, cropped)
                    p.end()
                    QPixmapCache.insert(key, pm)
            if pm is not None and not pm.isNull():
                self._cover_lbl.setStyleSheet("background: transparent;")
                self._cover_lbl.setPixmap(pm)
                return

        self._cover_lbl.setStyleSheet(
            f"background-color: {t.bg_hover}; border-radius: 8px;"
        )
        self._cover_lbl.setPixmap(get_icon_pixmap(self._fallback_icon, 26, t.text_secondary))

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

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.pos()):
            pos = event.pos()
            if not any(b.isVisible() and b.geometry().contains(pos) for b in self._action_btns):
                self.clicked.emit(self._kind, self._key)
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.clicked.emit(self._kind, self._key)
            return
        super().keyPressEvent(event)

    def _show_menu(self, pos) -> None:
        menu = QMenu(self)
        open_act = menu.addAction("Open album")
        rename_act = menu.addAction("Rename")
        del_act = menu.addAction("Delete album")
        act = menu.exec(self.mapToGlobal(pos))
        if act == open_act:
            self.clicked.emit(self._kind, self._key)
        elif act == rename_act:
            self.rename_requested.emit(self._key, self._title)
        elif act == del_act:
            self.delete_requested.emit(self._key, self._title)


# ======================================================================
# Unknown Faces Model (for Unassigned Faces smart album)
# ======================================================================

class _UnknownFacesModel(QAbstractListModel):
    def __init__(self, rows: List[Any]) -> None:
        super().__init__()
        self._rows = rows

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid():
            return None
        if role == Qt.ItemDataRole.UserRole:
            return self._rows[index.row()]
        return None


# ======================================================================
# Main AlbumsPanel (Overview + Inline Detail View)
# ======================================================================

class AlbumsPanel(QWidget):
    """Albums page showing Smart Albums, Custom Albums, and inline Album Detail."""

    def __init__(
        self,
        data_folder: Optional[Path] = None,
        parent: Optional[QWidget] = None,
        main_window: Optional["MainWindow"] = None,
    ) -> None:
        super().__init__(parent)
        self._data_folder = data_folder
        self._mw = main_window
        self._smart_tiles: List[_AlbumTile] = []
        self._custom_tiles: List[_AlbumTile] = []
        self._detail_kind: str = ""
        self._detail_key: str = ""
        self._detail_rows: List[Any] = []
        self._last_cols = 0

        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._stack = QStackedWidget()
        outer.addWidget(self._stack, stretch=1)

        # Page 0: Overview
        overview = QWidget()
        ov_layout = QVBoxLayout(overview)
        ov_layout.setContentsMargins(18, 18, 18, 20)
        ov_layout.setSpacing(20)

        self._header = PageHeader("Albums", "0 albums")
        self._header.setContentsMargins(6, 0, 6, 0)
        self._count_lbl = self._header.count_lbl

        self._new_album_btn = QPushButton("New album")
        self._new_album_btn.setProperty("variant", "primary")
        self._new_album_btn.setToolTip("Create a custom album")
        self._new_album_btn.clicked.connect(self._on_create_album)
        self._header.add_action(self._new_album_btn)
        ov_layout.addWidget(self._header)

        self._empty = EmptyStateWidget(
            "No albums yet. Scan photos to generate smart albums or create a custom album.",
            "New album",
        )
        self._empty.action_triggered.connect(self._on_create_album)
        ov_layout.addWidget(self._empty, stretch=1)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll_body = QWidget()
        sb_lay = QVBoxLayout(self._scroll_body)
        sb_lay.setContentsMargins(0, 4, 0, 0)
        sb_lay.setSpacing(22)

        # Smart albums section
        self._smart_sec = QWidget()
        sm_lay = QVBoxLayout(self._smart_sec)
        sm_lay.setContentsMargins(0, 0, 0, 0)
        sm_lay.setSpacing(10)
        sm_hdr = QLabel("Smart albums")
        sm_hdr.setProperty("role", "sectionTitle")
        sm_hdr.setContentsMargins(6, 0, 6, 0)
        sm_lay.addWidget(sm_hdr)
        self._smart_grid = QGridLayout()
        self._smart_grid.setContentsMargins(0, 0, 0, 0)
        self._smart_grid.setHorizontalSpacing(8)
        self._smart_grid.setVerticalSpacing(8)
        self._smart_grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        sm_lay.addLayout(self._smart_grid)
        sb_lay.addWidget(self._smart_sec)

        # Custom albums section
        self._custom_sec = QWidget()
        cu_lay = QVBoxLayout(self._custom_sec)
        cu_lay.setContentsMargins(0, 0, 0, 0)
        cu_lay.setSpacing(10)
        cu_hdr = QLabel("Your albums")
        cu_hdr.setProperty("role", "sectionTitle")
        cu_hdr.setContentsMargins(6, 0, 6, 0)
        cu_lay.addWidget(cu_hdr)
        self._custom_grid = QGridLayout()
        self._custom_grid.setContentsMargins(0, 0, 0, 0)
        self._custom_grid.setHorizontalSpacing(8)
        self._custom_grid.setVerticalSpacing(8)
        self._custom_grid.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        cu_lay.addLayout(self._custom_grid)
        sb_lay.addWidget(self._custom_sec)

        sb_lay.addStretch(1)
        self._scroll.setWidget(self._scroll_body)
        ov_layout.addWidget(self._scroll, stretch=1)
        self._stack.addWidget(overview)

        # Page 1: Inline Album Detail
        detail = QWidget()
        self._detail_page = detail
        d_lay = QVBoxLayout(detail)
        d_lay.setContentsMargins(24, 18, 24, 20)
        d_lay.setSpacing(14)

        d_hdr = QHBoxLayout()
        d_hdr.setContentsMargins(0, 0, 0, 0)
        d_hdr.setSpacing(10)

        back_btn = QPushButton("Albums")
        back_btn.setProperty("variant", "link")
        back_btn.setProperty("edge", "left")
        back_btn.setIcon(get_icon("chevron_left", 15, get_theme_manager().tokens.text_secondary))
        back_btn.setToolTip("Back to Albums")
        back_btn.clicked.connect(self._show_overview)
        d_hdr.addWidget(back_btn)

        self._detail_title = QLabel("")
        self._detail_title.setProperty("role", "pageTitle")
        d_hdr.addWidget(self._detail_title, alignment=Qt.AlignmentFlag.AlignBaseline)

        self._detail_count = QLabel("")
        self._detail_count.setProperty("role", "caption")
        d_hdr.addWidget(self._detail_count, alignment=Qt.AlignmentFlag.AlignBaseline)
        d_hdr.addStretch(1)

        self._detail_select_btn = QPushButton("Select")
        self._detail_select_btn.setCheckable(True)
        self._detail_select_btn.setToolTip("Select multiple faces to shift to a person")
        self._detail_select_btn.setVisible(False)
        self._detail_select_btn.toggled.connect(self._on_detail_select_toggled)
        d_hdr.addWidget(self._detail_select_btn)

        self._detail_recheck_btn = QPushButton("Recheck")
        self._detail_recheck_btn.setToolTip("Match unassigned faces against existing people")
        self._detail_recheck_btn.setVisible(False)
        self._detail_recheck_btn.clicked.connect(self._on_recheck_unknown_clicked)
        d_hdr.addWidget(self._detail_recheck_btn)

        self._detail_remove_btn = QPushButton("Remove selected")
        self._detail_remove_btn.setVisible(False)
        self._detail_remove_btn.clicked.connect(self._remove_selected_from_custom_album)
        d_hdr.addWidget(self._detail_remove_btn)

        self._detail_rename_btn = QPushButton("Rename")
        self._detail_rename_btn.setToolTip("Rename this album")
        self._detail_rename_btn.setVisible(False)
        self._detail_rename_btn.clicked.connect(self._rename_current_detail_album)
        d_hdr.addWidget(self._detail_rename_btn)

        self._detail_delete_btn = QPushButton("Delete")
        self._detail_delete_btn.setToolTip("Delete this album")
        self._detail_delete_btn.setVisible(False)
        self._detail_delete_btn.clicked.connect(self._delete_current_detail_album)
        d_hdr.addWidget(self._detail_delete_btn)
        d_lay.addLayout(d_hdr)

        self._detail_empty = EmptyStateWidget(
            "No photos in this album yet. Add photos from Photos or Favorites.",
            "Browse Photos",
            max_text_width=460,
        )
        self._detail_empty.action_triggered.connect(self._on_detail_empty_action)
        self._detail_empty.setVisible(False)
        d_lay.addWidget(self._detail_empty, stretch=1)

        self._detail_photo_grid = PhotoGridView(thumb_size=GRID_THUMB_SIZE)
        self._detail_photo_grid.photo_activated.connect(self._on_detail_photo_activated)
        self._detail_photo_grid.favorite_toggled.connect(self._on_detail_fav_toggled)
        self._detail_photo_grid.selection_changed.connect(self._on_detail_selection_changed)
        self._detail_photo_grid.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._detail_photo_grid.customContextMenuRequested.connect(self._on_detail_photo_menu)
        d_lay.addWidget(self._detail_photo_grid, stretch=1)

        self._detail_face_view = SelectableFaceView(
            detail, open_on_single_click=False, open_on_second_click=True, thumb_size=132
        )
        self._detail_face_view.setGridSize(QSize(138, 138))
        self._detail_face_view.setStyleSheet("QListView { background: transparent; border: none; outline: none; }")
        self._detail_face_view.face_activated.connect(self._on_unknown_face_clicked)
        self._detail_face_view.selection_changed.connect(self._on_face_selection_changed)
        self._detail_face_view.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._detail_face_view.customContextMenuRequested.connect(self._on_unknown_face_menu)
        self._detail_face_view.setVisible(False)
        d_lay.addWidget(self._detail_face_view, stretch=1)

        # Floating multi-select action bar for Unassigned Faces
        self._face_action_bar = QFrame(detail)
        self._face_action_bar.setProperty("surface", "toast")
        self._face_action_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        fbar_lay = QHBoxLayout(self._face_action_bar)
        fbar_lay.setContentsMargins(14, 8, 14, 8)
        fbar_lay.setSpacing(8)

        self._face_sel_lbl = QLabel("0 selected")
        self._face_sel_lbl.setProperty("role", "sectionTitle")
        fbar_lay.addWidget(self._face_sel_lbl)

        fbar_lay.addSpacing(6)

        self._face_all_btn = QPushButton("Select all")
        self._face_all_btn.setProperty("variant", "link")
        self._face_all_btn.clicked.connect(self._detail_face_view.select_all_faces)
        fbar_lay.addWidget(self._face_all_btn)

        self._face_remove_btn = QPushButton("Remove")
        self._face_remove_btn.setToolTip("Permanently remove selected face detections")
        self._face_remove_btn.clicked.connect(self._on_bulk_delete_unknown)
        fbar_lay.addWidget(self._face_remove_btn)

        self._face_shift_btn = QPushButton("Shift to person...")
        self._face_shift_btn.setProperty("variant", "primary")
        self._face_shift_btn.clicked.connect(self._on_bulk_shift_unknown)
        fbar_lay.addWidget(self._face_shift_btn)

        self._face_clear_btn = QPushButton("Clear")
        self._face_clear_btn.setProperty("variant", "link")
        self._face_clear_btn.setProperty("edge", "right")
        self._face_clear_btn.clicked.connect(self._clear_face_selection)
        fbar_lay.addWidget(self._face_clear_btn)

        self._face_action_bar.hide()

        self._stack.addWidget(detail)

    def set_data_folder(self, data_folder: Optional[Path]) -> None:
        self._data_folder = data_folder
        self._show_overview()

    def on_folder_changed(self) -> None:
        self._data_folder = self._mw.data_folder if self._mw else None
        self._show_overview()
        self.refresh()

    def on_hide(self) -> None:
        self._clear_face_selection()
        self._clear_tiles()
        self._detail_photo_grid.setModel(None)
        self._detail_face_view.setModel(None)
        self._detail_rows = []

    def refresh(self) -> None:
        if self._mw is not None:
            self._data_folder = self._mw.data_folder
        self.load_albums()
        # Revisiting the page while an album was open: reload that album's
        # contents (on_hide freed the models) instead of showing an empty grid.
        if self._stack.currentIndex() == 1 and self._detail_kind:
            if not self._detail_album_exists(self._detail_kind, self._detail_key):
                self._show_overview()
            else:
                self._open_album(self._detail_kind, self._detail_key)

    def _detail_album_exists(self, kind: str, key: str) -> bool:
        if self._data_folder is None or not (self._data_folder / "library.db").is_file():
            return False
        if kind == "custom":
            store = self._mw.collections_store if self._mw else None
            return bool(store) and any(a["id"] == key for a in store.list_albums())
        return kind == "smart" and key in ("group", "unknown", "docs")

    def _show_overview(self) -> None:
        self._clear_face_selection()
        self._detail_photo_grid.setModel(None)
        self._detail_face_view.setModel(None)
        self._detail_rows = []
        self._stack.setCurrentIndex(0)
        self.load_albums()

    def load_albums(self) -> None:
        self._clear_tiles()
        if self._data_folder is None or not (self._data_folder / "library.db").is_file():
            self._count_lbl.setText("0 albums")
            self._new_album_btn.setVisible(False)
            self._empty.setVisible(True)
            self._scroll.setVisible(False)
            return

        store = self._mw.collections_store if self._mw else None
        try:
            with Database(self._data_folder / "library.db") as db:
                all_images = db.get_all_images_with_thumbs()
                group_rows = db.get_group_photos()
                unknown_rows = db.get_unknown_faces()
                doc_rows = db.get_text_and_docs()
        except Exception:
            log.exception("Failed loading albums")
            all_images, group_rows, unknown_rows, doc_rows = [], [], [], []

        if group_rows:
            self._smart_tiles.append(
                _AlbumTile(
                    "smart", "group", "Group Photos", len(group_rows),
                    group_rows[0]["thumb_path"], "people", editable=False,
                )
            )
        if unknown_rows:
            self._smart_tiles.append(
                _AlbumTile(
                    "smart", "unknown", "Unassigned Faces", len(unknown_rows),
                    unknown_rows[0]["thumb_path"], "person", editable=False,
                )
            )
        if doc_rows:
            self._smart_tiles.append(
                _AlbumTile(
                    "smart", "docs", "Text & Documents", len(doc_rows),
                    doc_rows[0]["thumb_path"], "doc", editable=False,
                )
            )

        if store is not None:
            for alb in store.list_albums():
                photos = store.resolve_album_photos(alb["id"], all_images)
                cover = photos[0]["thumb_path"] if photos else None
                self._custom_tiles.append(
                    _AlbumTile(
                        "custom", alb["id"], alb["name"], len(photos),
                        cover, "albums", editable=True,
                    )
                )

        for tile in self._smart_tiles + self._custom_tiles:
            tile.clicked.connect(self._open_album)
            tile.rename_requested.connect(self._on_rename_album)
            tile.delete_requested.connect(self._on_delete_album)

        total = len(self._smart_tiles) + len(self._custom_tiles)
        self._count_lbl.setText(f"{total} album{'' if total == 1 else 's'}")
        self._new_album_btn.setVisible(total > 0)

        if total == 0:
            self._empty.setVisible(True)
            self._scroll.setVisible(False)
            return

        self._empty.setVisible(False)
        self._scroll.setVisible(True)
        self._smart_sec.setVisible(bool(self._smart_tiles))
        self._custom_sec.setVisible(bool(self._custom_tiles))
        self._relayout_tiles(force=True)

    def _relayout_tiles(self, force: bool = False) -> None:
        avail = max(240, self._scroll.viewport().width())
        cols = max(2, (avail + 8) // (_ALBUM_TILE_W + 8))
        if cols == self._last_cols and not force:
            return
        self._last_cols = cols
        for grid, tiles in (
            (self._smart_grid, self._smart_tiles),
            (self._custom_grid, self._custom_tiles),
        ):
            while grid.count():
                grid.takeAt(0)
            for i, tile in enumerate(tiles):
                grid.addWidget(tile, i // cols, i % cols)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._relayout_tiles()
        if self._face_action_bar.isVisible():
            self._position_face_action_bar()

    def _clear_tiles(self) -> None:
        self._smart_tiles.clear()
        self._custom_tiles.clear()
        self._last_cols = 0
        for grid in (self._smart_grid, self._custom_grid):
            while grid.count():
                item = grid.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.hide()
                    w.setParent(None)
                    w.deleteLater()

    # ==================================================================
    # Custom Album CRUD & Inline Detail View
    # ==================================================================

    def _on_create_album(self) -> None:
        if self._mw is None or self._data_folder is None:
            return
        name, ok = QInputDialog.getText(self, "New Album", "Album name:")
        if not ok or not name.strip():
            return
        self._mw.collections_store.create_album(name.strip())
        self.load_albums()
        self._mw._update_library_summary()
        self._mw.show_toast(f"Created album \"{name.strip()}\".")

    def _on_rename_album(self, album_id: str, current_name: str) -> None:
        if self._mw is None:
            return
        new_name, ok = QInputDialog.getText(
            self, "Rename Album", "Album name:", text=current_name
        )
        if ok and new_name.strip():
            self._mw.collections_store.rename_album(album_id, new_name.strip())
            self.load_albums()

    def _on_delete_album(self, album_id: str, current_name: str) -> None:
        if self._mw is None:
            return
        store = self._mw.collections_store
        backup = store.delete_album(album_id)
        self.load_albums()
        self._mw._update_library_summary()
        if backup is not None:
            def _undo() -> None:
                store.restore_album(backup)
                self.load_albums()
                self._mw._update_library_summary()

            self._mw.show_toast(f"Deleted \"{current_name}\".", undo_callback=_undo)

    def _open_album(self, kind: str, key: str) -> None:
        if self._data_folder is None:
            return
        self._detail_kind = kind
        self._detail_key = key
        self._detail_remove_btn.setVisible(False)
        self._clear_face_selection()

        with Database(self._data_folder / "library.db") as db:
            if kind == "smart" and key == "group":
                title = "Group Photos"
                self._detail_rows = list(db.get_group_photos())
                is_face = False
            elif kind == "smart" and key == "unknown":
                title = "Unassigned Faces"
                self._detail_rows = list(db.get_unknown_faces())
                is_face = True
            elif kind == "smart" and key == "docs":
                title = "Text & Documents"
                self._detail_rows = list(db.get_text_and_docs())
                is_face = False
            else:
                store = self._mw.collections_store if self._mw else None
                alb = next(
                    (a for a in (store.list_albums() if store else []) if a["id"] == key),
                    None,
                )
                title = alb["name"] if alb else "Album"
                all_imgs = db.get_all_images_with_thumbs()
                self._detail_rows = store.resolve_album_photos(key, all_imgs) if store else []
                is_face = False

        self._detail_title.setText(title)
        n = len(self._detail_rows)
        noun = "face" if is_face else "photo"
        self._detail_count.setText(f"{n:,} {noun}{'' if n == 1 else 's'}")

        is_custom = (kind == "custom")
        self._detail_rename_btn.setVisible(is_custom)
        self._detail_delete_btn.setVisible(is_custom)
        self._detail_select_btn.setVisible(is_face)
        self._detail_select_btn.setEnabled(n > 0)
        self._detail_recheck_btn.setVisible(is_face)
        self._detail_recheck_btn.setEnabled(n > 0)

        if is_face and n > 0:
            self._detail_empty.setVisible(False)
            self._detail_photo_grid.setVisible(False)
            self._detail_photo_grid.setModel(None)
            self._detail_face_view.setVisible(True)
            self._detail_face_view.setModel(_UnknownFacesModel(self._detail_rows))
        elif is_face and n == 0:
            self._detail_face_view.setVisible(False)
            self._detail_face_view.setModel(None)
            self._detail_photo_grid.setVisible(False)
            self._detail_photo_grid.setModel(PhotoGridModel([], GRID_THUMB_SIZE))
            self._detail_empty.set_content(
                "All unassigned faces have been matched or assigned.",
                "Back to Albums",
            )
            self._detail_empty.setVisible(True)
        elif n == 0:
            self._detail_face_view.setVisible(False)
            self._detail_face_view.setModel(None)
            self._detail_photo_grid.setVisible(False)
            self._detail_photo_grid.setModel(PhotoGridModel([], GRID_THUMB_SIZE))
            self._detail_empty.set_content(
                "No photos in this album yet. Add photos from Photos or Favorites.",
                "Browse Photos",
            )
            self._detail_empty.setVisible(True)
        else:
            self._detail_empty.setVisible(False)
            self._detail_face_view.setVisible(False)
            self._detail_face_view.setModel(None)
            self._detail_photo_grid.setVisible(True)
            if self._mw:
                favs = self._mw.collections_store.favorite_keys_for_rows(self._detail_rows)
                self._detail_photo_grid.set_favorite_ids(favs)
            self._detail_photo_grid.setModel(
                PhotoGridModel(self._detail_rows, GRID_THUMB_SIZE)
            )

        self._stack.setCurrentIndex(1)

    def _on_detail_empty_action(self) -> None:
        if self._detail_kind == "smart" and self._detail_key == "unknown":
            self._show_overview()
        elif self._mw is not None:
            self._mw.navigate_to("photos")

    def _rename_current_detail_album(self) -> None:
        if self._detail_kind != "custom" or self._mw is None:
            return
        cur = self._detail_title.text()
        self._on_rename_album(self._detail_key, cur)
        alb = next(
            (a for a in self._mw.collections_store.list_albums() if a["id"] == self._detail_key),
            None,
        )
        if alb is not None:
            self._detail_title.setText(alb["name"])

    def _delete_current_detail_album(self) -> None:
        if self._detail_kind != "custom" or self._mw is None:
            return
        aid = self._detail_key
        name = self._detail_title.text()
        self._show_overview()
        self._on_delete_album(aid, name)

    def _build_detail_photo_menu(self, row: Any):
        store = self._mw.collections_store
        is_fav = store.is_favorite(row)

        menu = QMenu(self)
        open_act = menu.addAction("Open")
        fav_act = menu.addAction("Remove from favorites" if is_fav else "Add to favorites")

        alb_menu = menu.addMenu("Add to album")
        alb_actions = {}
        for alb in store.list_albums():
            if self._detail_kind == "custom" and alb["id"] == self._detail_key:
                continue
            alb_actions[alb_menu.addAction(alb["name"])] = alb["id"]
        if alb_actions:
            alb_menu.addSeparator()
        new_alb_act = alb_menu.addAction("New album...")

        rem_act = None
        if self._detail_kind == "custom":
            menu.addSeparator()
            rem_act = menu.addAction("Remove from album")

        return menu, open_act, fav_act, alb_actions, new_alb_act, rem_act

    def _on_detail_photo_menu(self, pos) -> None:
        idx = self._detail_photo_grid.indexAt(pos)
        if not idx.isValid() or self._mw is None:
            return
        row = idx.data(Qt.ItemDataRole.UserRole)
        if row is None:
            return
        store = self._mw.collections_store
        menu, open_act, fav_act, alb_actions, new_alb_act, rem_act = (
            self._build_detail_photo_menu(row)
        )
        chosen = menu.exec(self._detail_photo_grid.viewport().mapToGlobal(pos))
        if chosen is None:
            return
        if chosen == open_act:
            self._on_detail_photo_activated(row)
        elif chosen == fav_act:
            self._on_detail_fav_toggled(row)
        elif chosen in alb_actions:
            target_id = alb_actions[chosen]
            store.add_to_album(target_id, [row])
            self._mw._update_library_summary()
            self._mw.show_toast("Added to album.")
        elif chosen == new_alb_act:
            name, ok = QInputDialog.getText(self, "New Album", "Album name:")
            if ok and name.strip():
                store.create_album(name.strip(), [row])
                self._mw._update_library_summary()
                self._mw.show_toast(f"Added to \"{name.strip()}\".")
        elif rem_act is not None and chosen == rem_act:
            store.remove_from_album(self._detail_key, [row])
            self._open_album("custom", self._detail_key)
            self._mw._update_library_summary()
            self._mw.show_toast("Removed from album.")

    def _on_detail_photo_activated(self, row: Any) -> None:
        if self._mw:
            self._mw._open_photo_viewer(row, self._detail_rows)

    def _on_detail_fav_toggled(self, row: Any) -> None:
        if self._mw is None:
            return
        self._mw.collections_store.toggle_favorite(row)
        self._mw._update_library_summary()
        favs = self._mw.collections_store.favorite_keys_for_rows(self._detail_rows)
        self._detail_photo_grid.set_favorite_ids(favs)

    def _on_detail_selection_changed(self, count: int) -> None:
        self._detail_remove_btn.setVisible(self._detail_kind == "custom" and count > 0)

    def _remove_selected_from_custom_album(self) -> None:
        if self._mw is None or self._detail_kind != "custom":
            return
        sel = self._detail_photo_grid.selected_rows()
        if not sel:
            return
        self._mw.collections_store.remove_from_album(self._detail_key, sel)
        self._open_album("custom", self._detail_key)
        self._mw._update_library_summary()

    def _on_detail_select_toggled(self, checked: bool) -> None:
        self._detail_face_view.set_selection_mode(checked)
        self._update_face_action_bar()

    def _on_face_selection_changed(self, _count: int) -> None:
        self._update_face_action_bar()

    def _clear_face_selection(self) -> None:
        self._detail_select_btn.setChecked(False)
        self._detail_face_view.set_selection_mode(False)
        self._face_action_bar.hide()

    def _update_face_action_bar(self) -> None:
        if not self._detail_face_view.isVisible():
            self._face_action_bar.hide()
            return
        sel = self._detail_face_view.selected_faces()
        count = len(sel)
        if count == 0:
            self._face_action_bar.hide()
            return
        self._face_sel_lbl.setText(f"{count} selected")
        self._face_all_btn.setVisible(count < len(self._detail_rows))
        self._position_face_action_bar()
        self._face_action_bar.show()
        self._face_action_bar.raise_()

    def _position_face_action_bar(self) -> None:
        self._face_action_bar.adjustSize()
        pw = self._detail_page.width() or self.width()
        ph = self._detail_page.height() or self.height()
        w = min(pw - 48, max(340, self._face_action_bar.sizeHint().width()))
        h = self._face_action_bar.sizeHint().height()
        self._face_action_bar.setFixedWidth(w)
        x = max(24, (pw - w) // 2)
        y = max(24, ph - h - 20)
        self._face_action_bar.move(x, y)

    def _on_bulk_shift_unknown(self) -> None:
        if self._data_folder is None:
            return
        sel = self._detail_face_view.selected_faces()
        if not sel:
            return
        face_ids = [int(f["id"]) for f in sel]
        dialog = MoveFaceDialog(None, self._data_folder, self, face_count=len(face_ids))
        if dialog.exec() == QDialog.DialogCode.Accepted:
            target_id, new_name = dialog.get_result()
            moved, dest_name = bulk_reassign_faces(
                self._data_folder, face_ids, target_id, new_name
            )
            if moved > 0:
                self._open_album("smart", "unknown")
                if self._mw:
                    self._mw._update_library_summary()
                    noun = "face" if moved == 1 else "faces"
                    self._mw.show_toast(f"Shifted {moved} {noun} to \"{dest_name}\".")

    def _on_bulk_delete_unknown(self) -> None:
        sel = self._detail_face_view.selected_faces()
        if not sel:
            return
        self._delete_unknown_faces([int(f["id"]) for f in sel])

    def _delete_unknown_faces(self, face_ids: List[int]) -> None:
        if self._data_folder is None or not face_ids:
            return
        if not confirm_delete_faces(self, len(face_ids)):
            return
        removed = bulk_delete_faces(self._data_folder, face_ids)
        if removed > 0:
            self._open_album("smart", "unknown")
            if self._mw:
                self._mw._update_library_summary()
                noun = "face" if removed == 1 else "faces"
                self._mw.show_toast(f"Permanently removed {removed} {noun}.")

    def _on_recheck_unknown_clicked(self) -> None:
        if self._data_folder is None:
            return
        summary = recheck_unassigned_faces(self._data_folder)
        if not summary:
            QMessageBox.information(
                self,
                "Recheck Complete",
                "No remaining unassigned faces matched existing people.",
            )
            return
        self._open_album("smart", "unknown")
        if self._mw:
            self._mw._update_library_summary()
        lines = [
            f"Moved {cnt} face{'s' if cnt != 1 else ''} to {name}"
            for name, cnt in summary.items()
        ]
        QMessageBox.information(self, "Matched Faces", "\n".join(lines))

    def _on_unknown_face_clicked(self, item: Any) -> None:
        face = item.data(Qt.ItemDataRole.UserRole) if isinstance(item, QModelIndex) else item
        if face is None or self._data_folder is None:
            return
        with Database(self._data_folder / "library.db") as db:
            img = db.get_image_by_id(face["image_id"])
        if img is not None and self._mw:
            self._mw._open_photo_viewer(img)

    def _on_unknown_face_menu(self, pos) -> None:
        idx = self._detail_face_view.indexAt(pos)
        if not idx.isValid() or self._data_folder is None:
            return
        face = idx.data(Qt.ItemDataRole.UserRole)
        if face is None:
            return
        selected = self._detail_face_view.selected_faces()
        multi_selected = len(selected) > 1 and any(f["id"] == face["id"] for f in selected)

        menu = QMenu(self)
        shift_multi_act = None
        delete_multi_act = None
        if multi_selected:
            n = len(selected)
            shift_multi_act = menu.addAction(f"Shift {n} selected to person...")
            delete_multi_act = menu.addAction(f"Remove {n} selected faces...")
            menu.addSeparator()
        view_act = menu.addAction("View full photo")
        assign_act = menu.addAction("Assign to person...")
        menu.addSeparator()
        delete_act = menu.addAction("Remove face permanently...")
        act = menu.exec(self._detail_face_view.viewport().mapToGlobal(pos))
        if shift_multi_act is not None and act == shift_multi_act:
            self._on_bulk_shift_unknown()
        elif delete_multi_act is not None and act == delete_multi_act:
            self._on_bulk_delete_unknown()
        elif act == view_act:
            self._on_unknown_face_clicked(idx)
        elif act == assign_act:
            dialog = MoveFaceDialog(None, self._data_folder, self)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                target_id, new_name = dialog.get_result()
                moved, dest_name = bulk_reassign_faces(
                    self._data_folder, [face["id"]], target_id, new_name
                )
                self._open_album("smart", "unknown")
                if self._mw:
                    self._mw._update_library_summary()
                    if moved > 0:
                        self._mw.show_toast(f"Shifted 1 face to \"{dest_name}\".")
        elif act == delete_act:
            self._delete_unknown_faces([int(face["id"])])
