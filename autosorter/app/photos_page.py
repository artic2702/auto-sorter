"""
Photos and Favorites pages for Auto-Sorter.

Features:
- Shared 24 px content margins matching Home
- Virtualized PhotoGridView (4 px gaps, 8 px corners, hover heart, multi-select)
- Sort selector (Newest first / Oldest first / Name A-Z) & Select mode toggle
- Floating multi-select action bar (Favorite, Add to album, Export selected, Clear)
- Quiet borderless empty states
"""

from __future__ import annotations

import logging
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Any, List, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from autosorter.app.icons import get_icon
from autosorter.app.photo_grid import GRID_THUMB_SIZE, PhotoGridModel, PhotoGridView
from autosorter.app.theme import ThemeTokens, get_theme_manager
from autosorter.app.widgets import EmptyStateWidget, PageHeader
from autosorter.core.db import Database

if TYPE_CHECKING:
    from autosorter.app.main_window import MainWindow

log = logging.getLogger(__name__)

# Export workers that did not stop within their shutdown timeout. Kept at module level so a
# running QThread is never destroyed (or its last reference dropped) even if the page that
# started it is gone. We never call QThread.terminate().
_RETIRED_EXPORT_WORKERS: List[QThread] = []


def _prune_retired_exports() -> None:
    """Release retired export workers that have genuinely finished running."""
    for w in list(_RETIRED_EXPORT_WORKERS):
        if not isValid(w):
            _RETIRED_EXPORT_WORKERS.remove(w)
        elif not w.isRunning():
            _RETIRED_EXPORT_WORKERS.remove(w)
            w.deleteLater()


class _CopyExportWorker(QThread):
    """Copies selected image files to a destination directory off the UI thread."""

    done = Signal(int, str)

    def __init__(self, paths: List[str], dest_dir: Path) -> None:
        super().__init__()
        self._paths = paths
        self._dest_dir = dest_dir
        self._cancel = False

    def cancel(self) -> None:
        """Stop after the file currently being copied."""
        self._cancel = True

    def run(self) -> None:
        copied = 0
        self._dest_dir.mkdir(parents=True, exist_ok=True)
        for p in self._paths:
            if self._cancel:
                break
            src = Path(p)
            if not src.is_file():
                continue
            target = self._dest_dir / src.name
            if target.exists():
                stem, suf = src.stem, src.suffix
                n = 2
                while target.exists():
                    target = self._dest_dir / f"{stem}_{n}{suf}"
                    n += 1
            try:
                shutil.copy2(src, target)
                copied += 1
            except Exception:
                log.exception("Failed copying %s", src)
        self.done.emit(copied, str(self._dest_dir))


class _BaseGalleryPage(QWidget):
    """Shared virtualized gallery implementation for Photos and Favorites."""

    def __init__(
        self,
        main_window: "MainWindow",
        favorites_only: bool = False,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._mw = main_window
        self._favorites_only = favorites_only
        self._rows: List[Any] = []
        self._export_worker: Optional[_CopyExportWorker] = None

        self._build_ui()
        get_theme_manager().theme_changed.connect(self._on_theme_changed)
        self._on_theme_changed(get_theme_manager().tokens)
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 20)
        root.setSpacing(14)

        # Shared page header
        self._header = PageHeader("Favorites" if self._favorites_only else "Photos", "0 photos")
        self._title_lbl = self._header.title_lbl
        self._count_lbl = self._header.count_lbl

        self._sort_combo = QComboBox()
        self._sort_combo.addItem("Newest first", "newest")
        self._sort_combo.addItem("Oldest first", "oldest")
        self._sort_combo.addItem("Name A–Z", "name")
        self._sort_combo.currentIndexChanged.connect(self._apply_sort_and_show)
        combo_lay = QHBoxLayout(self._sort_combo)
        combo_lay.setContentsMargins(0, 0, 8, 0)
        combo_lay.addStretch(1)
        self._sort_chevron = QLabel()
        self._sort_chevron.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        combo_lay.addWidget(self._sort_chevron, alignment=Qt.AlignmentFlag.AlignVCenter)
        self._header.add_action(self._sort_combo)

        self._select_btn = QPushButton("Select")
        self._select_btn.setCheckable(True)
        self._select_btn.setToolTip("Toggle multi-selection mode")
        self._select_btn.toggled.connect(self._on_select_toggled)
        self._header.add_action(self._select_btn)

        root.addWidget(self._header)

        # Empty state
        if self._favorites_only:
            self._empty = EmptyStateWidget(
                "No favorite photos yet. Hover any photo and click the heart to save it here.",
                "Browse Photos",
                max_text_width=480,
            )
            self._empty.action_triggered.connect(lambda: self._mw.navigate_to("photos"))
        else:
            self._empty = EmptyStateWidget(
                "No photos scanned yet. Scan your folder from Home to browse your library.",
                "Go to Home",
                max_text_width=480,
            )
            self._empty.action_triggered.connect(lambda: self._mw.navigate_to("home"))
        root.addWidget(self._empty, stretch=1)

        # Virtualized grid
        self._grid = PhotoGridView(
            thumb_size=GRID_THUMB_SIZE,
            favorites_page_mode=self._favorites_only,
        )
        self._grid.photo_activated.connect(self._on_photo_activated)
        self._grid.favorite_toggled.connect(self._on_favorite_toggled)
        self._grid.selection_changed.connect(self._on_selection_changed)
        root.addWidget(self._grid, stretch=1)

        # Floating multi-select action bar (anchored at bottom of page)
        self._action_bar = QFrame(self)
        self._action_bar.setProperty("surface", "toast")
        self._action_bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar_layout = QHBoxLayout(self._action_bar)
        bar_layout.setContentsMargins(14, 8, 14, 8)
        bar_layout.setSpacing(8)

        self._sel_count_lbl = QLabel("0 selected")
        self._sel_count_lbl.setProperty("role", "sectionTitle")
        bar_layout.addWidget(self._sel_count_lbl)

        bar_layout.addSpacing(8)

        self._bar_fav_btn = QPushButton("Unfavorite" if self._favorites_only else "Favorite")
        self._bar_fav_btn.clicked.connect(self._on_bulk_favorite)
        bar_layout.addWidget(self._bar_fav_btn)

        self._bar_album_btn = QPushButton("Add to album")
        self._bar_album_btn.clicked.connect(self._on_bulk_add_to_album)
        bar_layout.addWidget(self._bar_album_btn)

        self._bar_export_btn = QPushButton("Export")
        self._bar_export_btn.setProperty("variant", "primary")
        self._bar_export_btn.clicked.connect(self._on_bulk_export)
        bar_layout.addWidget(self._bar_export_btn)

        self._bar_clear_btn = QPushButton("Clear")
        self._bar_clear_btn.setProperty("variant", "link")
        self._bar_clear_btn.setProperty("edge", "right")
        self._bar_clear_btn.setToolTip("Clear selection")
        self._bar_clear_btn.clicked.connect(self._clear_selection)
        bar_layout.addWidget(self._bar_clear_btn)

        self._action_bar.hide()

    # ==================================================================
    # Lifecycle & Data
    # ==================================================================

    def on_folder_changed(self) -> None:
        self._clear_selection()
        self._grid.setModel(None)
        self._rows = []
        self.refresh()

    def on_hide(self) -> None:
        self._clear_selection()
        self._grid.setModel(None)
        self._rows = []

    def refresh(self) -> None:
        data_folder = self._mw.data_folder
        store = self._mw.collections_store

        if data_folder is None or not (data_folder / "library.db").is_file():
            self._rows = []
            self._show_empty(True)
            self._count_lbl.setText("0 photos")
            return

        try:
            with Database(data_folder / "library.db") as db:
                all_images = db.get_all_images_with_thumbs()
        except Exception:
            log.exception("Failed loading images")
            all_images = []

        if self._favorites_only:
            self._rows = store.resolve_favorites(all_images)
        else:
            self._rows = list(all_images)

        self._apply_sort_and_show()

    def _apply_sort_and_show(self) -> None:
        mode = self._sort_combo.currentData() or "newest"
        rows = list(self._rows)
        if mode == "newest":
            rows.sort(
                key=lambda r: (r["taken_at"] or "", r["id"]),
                reverse=True,
            )
        elif mode == "oldest":
            rows.sort(key=lambda r: (r["taken_at"] or "", r["id"]))
        elif mode == "name":
            rows.sort(key=lambda r: Path(r["path"]).name.lower())

        store = self._mw.collections_store
        fav_ids = store.favorite_keys_for_rows(rows)
        self._grid.set_favorite_ids(fav_ids)

        n = len(rows)
        noun = "favorite" if self._favorites_only else "photo"
        self._count_lbl.setText(f"{n:,} {noun}{'' if n == 1 else 's'}")

        if not rows:
            self._grid.setModel(None)
            self._show_empty(True)
            return

        self._show_empty(False)
        self._grid.setModel(PhotoGridModel(rows, GRID_THUMB_SIZE))

    def _show_empty(self, is_empty: bool) -> None:
        self._empty.setVisible(is_empty)
        self._grid.setVisible(not is_empty)
        self._sort_combo.setEnabled(not is_empty)
        self._select_btn.setEnabled(not is_empty)
        if is_empty:
            self._action_bar.hide()

    # ==================================================================
    # Interactions
    # ==================================================================

    def _on_photo_activated(self, row: Any) -> None:
        model = self._grid.model()
        rows = model.rows() if isinstance(model, PhotoGridModel) else self._rows
        self._mw._open_photo_viewer(row, rows)

    def _on_favorite_toggled(self, row: Any) -> None:
        store = self._mw.collections_store
        now_fav = store.toggle_favorite(row)
        self._mw._update_library_summary()

        if self._favorites_only and not now_fav:
            def _undo() -> None:
                store.set_favorite(row, True)
                self._mw._update_library_summary()
                self.refresh()

            self._mw.show_toast("Removed from Favorites.", undo_callback=_undo)
            self.refresh()
        else:
            model = self._grid.model()
            rows = model.rows() if isinstance(model, PhotoGridModel) else self._rows
            self._grid.set_favorite_ids(store.favorite_keys_for_rows(rows))

    def _on_select_toggled(self, checked: bool) -> None:
        self._grid.set_selection_mode(checked)
        self._update_action_bar()

    def _on_selection_changed(self, _count: int) -> None:
        self._update_action_bar()

    def _clear_selection(self) -> None:
        self._select_btn.setChecked(False)
        self._grid.clearSelection()
        self._action_bar.hide()

    def _update_action_bar(self) -> None:
        sel = self._grid.selected_rows()
        count = len(sel)
        if count == 0:
            self._action_bar.hide()
            return
        self._sel_count_lbl.setText(f"{count} selected")
        if self._favorites_only:
            self._bar_fav_btn.setText("Remove favorite")
        else:
            store = self._mw.collections_store
            all_fav = all(store.is_favorite(r) for r in sel)
            self._bar_fav_btn.setText("Unfavorite" if all_fav else "Favorite")
        self._position_action_bar()
        self._action_bar.show()
        self._action_bar.raise_()

    def _position_action_bar(self) -> None:
        self._action_bar.adjustSize()
        w = min(self.width() - 48, max(360, self._action_bar.sizeHint().width()))
        h = self._action_bar.sizeHint().height()
        self._action_bar.setFixedWidth(w)
        x = max(24, (self.width() - w) // 2)
        y = max(24, self.height() - h - 20)
        self._action_bar.move(x, y)

    def _on_bulk_favorite(self) -> None:
        sel = self._grid.selected_rows()
        if not sel:
            return
        store = self._mw.collections_store
        if self._favorites_only or all(store.is_favorite(r) for r in sel):
            store.remove_favorites(sel)
            self._mw._update_library_summary()
            self._mw.show_toast(
                f"Removed {len(sel)} photo{'s' if len(sel) != 1 else ''} from Favorites.",
                undo_callback=lambda: (
                    store.add_favorites(sel),
                    self._mw._update_library_summary(),
                    self.refresh(),
                ),
            )
            if self._favorites_only:
                self._clear_selection()
                self.refresh()
                return
        else:
            added = store.add_favorites(sel)
            self._mw._update_library_summary()
            self._mw.show_toast(
                f"Added {added or len(sel)} photo{'s' if len(sel) != 1 else ''} to Favorites."
            )
        model = self._grid.model()
        rows = model.rows() if isinstance(model, PhotoGridModel) else self._rows
        self._grid.set_favorite_ids(store.favorite_keys_for_rows(rows))
        self._update_action_bar()

    def _on_bulk_add_to_album(self) -> None:
        sel = self._grid.selected_rows()
        if not sel:
            return
        store = self._mw.collections_store
        menu = QMenu(self)
        albums = store.list_albums()
        for alb in albums:
            act = menu.addAction(f"{alb['name']} ({alb['count']})")
            act.triggered.connect(
                lambda _c=False, aid=alb["id"], name=alb["name"]: self._add_sel_to_album(aid, name, sel)
            )
        if albums:
            menu.addSeparator()
        new_act = menu.addAction("New album...")
        new_act.triggered.connect(lambda: self._create_album_from_sel(sel))

        pos = self._bar_album_btn.mapToGlobal(self._bar_album_btn.rect().topLeft())
        menu.exec(pos)

    def _add_sel_to_album(self, album_id: str, name: str, sel: List[Any]) -> None:
        added = self._mw.collections_store.add_to_album(album_id, sel)
        self._mw._update_library_summary()
        self._mw.show_toast(f"Added {added} photo{'s' if added != 1 else ''} to \"{name}\".")

    def _create_album_from_sel(self, sel: List[Any]) -> None:
        name, ok = QInputDialog.getText(self, "New album", "Album name:")
        if not ok or not name.strip():
            return
        self._mw.collections_store.create_album(name.strip(), sel)
        self._mw._update_library_summary()
        self._mw.show_toast(f"Created album \"{name.strip()}\" with {len(sel)} photos.")

    def _on_bulk_export(self) -> None:
        sel = self._grid.selected_rows()
        if not sel:
            return
        folder = QFileDialog.getExistingDirectory(self, "Export selected photos to")
        if not folder:
            return
        paths = [r["path"] for r in sel if r["path"]]
        _prune_retired_exports()
        if self._export_worker is not None:
            # A previous export is still finishing; never overwrite a running QThread.
            if self._export_worker.isRunning():
                _RETIRED_EXPORT_WORKERS.append(self._export_worker)
            self._export_worker = None
        self._bar_export_btn.setEnabled(False)
        self._export_worker = _CopyExportWorker(paths, Path(folder))
        self._export_worker.done.connect(self._on_bulk_export_done)
        self._export_worker.start()

    def stop_export(self, timeout_ms: int = 5000) -> bool:
        """Cancel a running bulk export and wait for it. Never terminates the thread.

        If it does not stop in time it is kept (retired) until it actually finishes.
        """
        worker = self._export_worker
        if worker is None:
            return True
        worker.cancel()
        stopped = (not worker.isRunning()) or worker.wait(timeout_ms)
        self._export_worker = None
        if stopped:
            if isValid(worker):
                worker.deleteLater()
            return True
        log.warning("Bulk export did not stop within %d ms; keeping it until it finishes", timeout_ms)
        _RETIRED_EXPORT_WORKERS.append(worker)
        return False

    def _on_bulk_export_done(self, copied: int, dest: str) -> None:
        self._bar_export_btn.setEnabled(True)
        # done is emitted from inside run(); keep the reference so the QThread object
        # is not dropped while it is still returning. It is released lazily once idle
        # (next export / stop_export).
        self._mw.show_toast(f"Exported {copied} photo{'s' if copied != 1 else ''} to {Path(dest).name}.")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._action_bar.isVisible():
            self._position_action_bar()

    def _on_theme_changed(self, t: ThemeTokens) -> None:
        from autosorter.app.icons import get_icon_pixmap

        self._sort_chevron.setPixmap(get_icon_pixmap("chevron_down", 13, t.text_secondary))
        self._bar_fav_btn.setIcon(get_icon("favorites", 14, t.text_primary))
        self._bar_album_btn.setIcon(get_icon("albums", 14, t.text_primary))
        self._grid.viewport().update()


class PhotosPage(_BaseGalleryPage):
    """All Photos gallery page."""

    def __init__(self, main_window: "MainWindow", parent: Optional[QWidget] = None) -> None:
        super().__init__(main_window, favorites_only=False, parent=parent)


class FavoritesPage(_BaseGalleryPage):
    """Favorites gallery page."""

    def __init__(self, main_window: "MainWindow", parent: Optional[QWidget] = None) -> None:
        super().__init__(main_window, favorites_only=True, parent=parent)
