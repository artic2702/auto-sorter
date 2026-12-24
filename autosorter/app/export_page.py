"""
Export page — 3 quiet steps (What to export, Where, Go) with background progress,
X of Y counter, Cancel button, plain-language errors, and an Open folder toast.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from PySide6.QtCore import Qt, QThread, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from autosorter.app.widgets import ElidedLabel, EmptyStateWidget, PageHeader, person_label_map

if TYPE_CHECKING:
    from autosorter.app.main_window import MainWindow
    from autosorter.core.export_worker import ExportWorker

log = logging.getLogger(__name__)

# Export workers that did not stop within their timeout. A QThread must never be destroyed
# (or have its last Python reference dropped) while it is still running, so they are parked
# here at module level until they really finish. We never call QThread.terminate().
_RETIRED_EXPORT_WORKERS: List[QThread] = []


def _prune_retired_workers() -> None:
    """Release retired export workers that have genuinely finished running."""
    for w in list(_RETIRED_EXPORT_WORKERS):
        if not isValid(w):
            _RETIRED_EXPORT_WORKERS.remove(w)
        elif not w.isRunning():
            _RETIRED_EXPORT_WORKERS.remove(w)
            w.deleteLater()


def _divider() -> QFrame:
    d = QFrame()
    d.setObjectName("SectionDivider")
    d.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    d.setFrameShape(QFrame.Shape.NoFrame)
    d.setFixedHeight(1)
    return d


def _friendly_export_error(raw: str) -> str:
    low = (raw or "").lower()
    if "permission" in low or "access is denied" in low:
        return "Cannot write to that folder. Choose another folder or check folder permissions."
    if "space" in low or "disk full" in low:
        return "Not enough free disk space in the destination folder."
    if "not found" in low or "no such file" in low:
        return "The photo or destination folder could not be found."
    return "Could not complete the export. Please verify the destination folder and try again."


def _photos_phrase(count: int) -> str:
    return f"{count:,} photo{'' if count == 1 else 's'}"


class ExportPage(QWidget):
    """Three-step offline library exporter."""

    def __init__(self, main_window: "MainWindow", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._mw = main_window
        self._dest_folder: Optional[Path] = None
        self._worker: Optional["ExportWorker"] = None
        self._running = False
        self._completed_once = False
        self._total_available = 0

        self._build_ui()
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 20)
        root.setSpacing(14)

        self._header = PageHeader("Export")
        root.addWidget(self._header)

        self._empty = EmptyStateWidget(
            "Scan a photo folder from Home before exporting organized folders.",
            "Go to Home",
        )
        self._empty.action_triggered.connect(lambda: self._mw.navigate_to("home"))
        root.addWidget(self._empty, stretch=1)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setViewportMargins(0, 0, 0, 0)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 4, 0, 12)
        lay.setSpacing(20)

        # ---- Step 1: What to export ----
        s1 = QVBoxLayout()
        s1.setSpacing(10)
        h1 = QLabel("1. What to export")
        h1.setProperty("role", "sectionTitle")
        s1.addWidget(h1)

        s1_sub = QLabel(
            "Copies photos into folders by person name. Originals are never modified."
        )
        s1_sub.setProperty("role", "secondary")
        s1_sub.setWordWrap(True)
        s1.addWidget(s1_sub)

        self._rb_all_people = QRadioButton("All people")
        self._rb_all_people.setChecked(True)
        self._rb_selected_people = QRadioButton("Selected people only")
        grp = QButtonGroup(self)
        grp.addButton(self._rb_all_people)
        grp.addButton(self._rb_selected_people)
        self._rb_all_people.toggled.connect(self._on_people_mode_changed)
        s1.addWidget(self._rb_all_people)
        s1.addWidget(self._rb_selected_people)

        self._people_box = QWidget()
        p_lay = QVBoxLayout(self._people_box)
        p_lay.setContentsMargins(24, 2, 0, 4)
        p_lay.setSpacing(6)

        sel_links = QHBoxLayout()
        sel_links.setContentsMargins(0, 0, 0, 0)
        sel_links.setSpacing(12)
        all_btn = QPushButton("Select all")
        all_btn.setProperty("variant", "link")
        all_btn.setProperty("edge", "left")
        all_btn.clicked.connect(self._select_all_people)
        sel_links.addWidget(all_btn)

        none_btn = QPushButton("Select none")
        none_btn.setProperty("variant", "link")
        none_btn.clicked.connect(self._deselect_all_people)
        sel_links.addWidget(none_btn)
        sel_links.addStretch(1)
        p_lay.addLayout(sel_links)

        self._people_list = QListWidget()
        self._people_list.setStyleSheet("QListWidget { padding: 0px; margin: 0px; }")
        self._people_list.setMaximumWidth(460)
        self._people_list.setMaximumHeight(160)
        self._people_list.itemChanged.connect(lambda _it: self._on_selection_edited())
        p_lay.addWidget(self._people_list)

        self._people_box.setVisible(False)
        s1.addWidget(self._people_box)

        inc_lbl = QLabel("Additional folders")
        inc_lbl.setProperty("role", "caption")
        inc_lbl.setContentsMargins(0, 4, 0, 0)
        s1.addWidget(inc_lbl)

        self._cb_group = QCheckBox("Group photos (2+ people)")
        self._cb_group.setChecked(True)
        self._cb_unknown = QCheckBox("Unassigned faces")
        self._cb_unknown.setChecked(True)
        self._cb_docs = QCheckBox("Text && Documents")
        self._cb_docs.setChecked(True)
        for cb in (self._cb_group, self._cb_unknown, self._cb_docs):
            cb.toggled.connect(lambda _c: self._on_selection_edited())
            s1.addWidget(cb)

        lay.addLayout(s1)
        lay.addWidget(_divider())

        # ---- Step 2: Where ----
        s2 = QVBoxLayout()
        s2.setSpacing(10)
        h2 = QLabel("2. Where to save")
        h2.setProperty("role", "sectionTitle")
        s2.addWidget(h2)

        dest_row = QHBoxLayout()
        dest_row.setSpacing(12)
        self._dest_lbl = ElidedLabel(
            "No destination folder chosen", Qt.TextElideMode.ElideMiddle
        )
        self._dest_lbl.setProperty("role", "secondary")
        self._dest_lbl.setMaximumWidth(480)
        dest_row.addWidget(self._dest_lbl, stretch=1)

        self._choose_dest_btn = QPushButton("Choose folder...")
        self._choose_dest_btn.setToolTip("Choose where exported folders will be created")
        self._choose_dest_btn.clicked.connect(self._pick_dest)
        dest_row.addWidget(self._choose_dest_btn)
        dest_row.addStretch(1)
        s2.addLayout(dest_row)

        lay.addLayout(s2)
        lay.addStretch(1)

        self._scroll.setWidget(body)
        root.addWidget(self._scroll, stretch=1)

        # ---- Step 3: Sticky footer bar so Start export is never clipped ----
        self._footer = QWidget()
        f_lay = QVBoxLayout(self._footer)
        f_lay.setContentsMargins(0, 4, 0, 0)
        f_lay.setSpacing(10)
        f_lay.addWidget(_divider())

        h3 = QLabel("3. Export")
        h3.setProperty("role", "sectionTitle")
        f_lay.addWidget(h3)

        self._summary_lbl = QLabel("Choose a destination folder above, then start exporting.")
        self._summary_lbl.setProperty("role", "secondary")
        f_lay.addWidget(self._summary_lbl)

        prog_row = QHBoxLayout()
        prog_row.setSpacing(12)
        self._progress = QProgressBar()
        self._progress.setMaximumWidth(440)
        self._progress.setVisible(False)
        prog_row.addWidget(self._progress, stretch=1)

        self._progress_count_lbl = QLabel("")
        self._progress_count_lbl.setProperty("role", "caption")
        self._progress_count_lbl.setVisible(False)
        prog_row.addWidget(self._progress_count_lbl)
        prog_row.addStretch(1)
        f_lay.addLayout(prog_row)

        self._progress_detail = ElidedLabel("")
        self._progress_detail.setProperty("role", "caption")
        self._progress_detail.setVisible(False)
        f_lay.addWidget(self._progress_detail)

        act_row = QHBoxLayout()
        act_row.setSpacing(10)
        self._start_btn = QPushButton("Start export")
        self._start_btn.setProperty("variant", "primary")
        self._start_btn.setToolTip("Copy selected photos into organized folders")
        self._start_btn.clicked.connect(self._start_export)
        act_row.addWidget(self._start_btn)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setToolTip("Stop export after the current photo")
        self._cancel_btn.setVisible(False)
        self._cancel_btn.clicked.connect(self._cancel_export)
        act_row.addWidget(self._cancel_btn)

        act_row.addStretch(1)
        f_lay.addLayout(act_row)
        root.addWidget(self._footer)

    # ==================================================================
    # Lifecycle & People Population
    # ==================================================================

    def on_folder_changed(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        data_folder = self._mw.data_folder
        self._total_available = 0
        if data_folder is None or not (data_folder / "library.db").is_file():
            self._empty.setVisible(True)
            self._scroll.setVisible(False)
            self._footer.setVisible(False)
            self._header.set_count("")
            return

        persons: list = []
        face_ids_map = None
        img_count = 0
        try:
            from autosorter.core.db import Database

            with Database(data_folder / "library.db") as db:
                img_count = len(db.get_all_images_with_thumbs())
                persons = db.get_all_persons()
                if self._mw.collections_store.list_hidden_people():
                    face_ids_map = db.get_person_face_ids_map()
        except Exception:
            log.exception("Failed loading Export page data")

        self._total_available = img_count
        if img_count == 0:
            self._empty.setVisible(True)
            self._scroll.setVisible(False)
            self._footer.setVisible(False)
            self._header.set_count("")
            return

        self._empty.setVisible(False)
        self._scroll.setVisible(True)
        self._footer.setVisible(True)
        self._header.set_count(f"{_photos_phrase(img_count)} available")

        visible_persons, _ = self._mw.collections_store.filter_visible_persons(
            persons, face_ids_map
        )
        labels = person_label_map(visible_persons)
        self._people_list.blockSignals(True)
        self._people_list.clear()
        for p in visible_persons:
            name = labels.get(p["id"], p["display_name"])
            item = QListWidgetItem(f"{name} ({p['face_count']})")
            item.setData(Qt.ItemDataRole.UserRole, p["id"])
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self._people_list.addItem(item)
        self._people_list.blockSignals(False)

        self._update_controls()

    def _estimate_export_count(self) -> int:
        data_folder = self._mw.data_folder
        if data_folder is None or not (data_folder / "library.db").is_file():
            return 0
        if self._rb_all_people.isChecked() and (
            self._cb_group.isChecked() or self._cb_unknown.isChecked() or self._cb_docs.isChecked()
        ):
            return self._total_available
        try:
            from autosorter.core.db import Database

            image_ids = set()
            with Database(data_folder / "library.db") as db:
                pids = self._selected_person_ids()
                if pids is None:
                    for p in db.get_all_persons():
                        for row in db.get_images_for_person(p["id"]):
                            image_ids.add(row["id"])
                else:
                    for pid in pids:
                        for row in db.get_images_for_person(pid):
                            image_ids.add(row["id"])
                if self._cb_group.isChecked():
                    for row in db.get_group_photos():
                        image_ids.add(row["id"])
                if self._cb_unknown.isChecked():
                    for row in db.get_unknown_faces():
                        image_ids.add(row["image_id"])
                if self._cb_docs.isChecked():
                    for row in db.get_text_and_docs():
                        image_ids.add(row["id"])
            return len(image_ids)
        except Exception:
            return self._total_available

    # ==================================================================
    # Controls & Export Worker
    # ==================================================================

    def _on_selection_edited(self) -> None:
        self._completed_once = False
        self._update_controls()

    def _on_people_mode_changed(self) -> None:
        self._completed_once = False
        self._people_box.setVisible(self._rb_selected_people.isChecked())
        self._update_controls()

    def _select_all_people(self) -> None:
        for i in range(self._people_list.count()):
            self._people_list.item(i).setCheckState(Qt.CheckState.Checked)
        self._on_selection_edited()

    def _deselect_all_people(self) -> None:
        for i in range(self._people_list.count()):
            self._people_list.item(i).setCheckState(Qt.CheckState.Unchecked)
        self._on_selection_edited()

    def _selected_person_ids(self) -> Optional[List[int]]:
        if self._rb_all_people.isChecked():
            return None
        return [
            self._people_list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self._people_list.count())
            if self._people_list.item(i).checkState() == Qt.CheckState.Checked
        ]

    def _pick_dest(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose export destination")
        if not folder:
            return
        # Exporting into the photo folder would put copies where the next scan finds them,
        # duplicating the library. Refuse that destination (equal to, or inside, the library).
        photo_folder = self._mw.photo_folder
        if photo_folder is not None:
            try:
                inside_library = Path(folder).resolve().is_relative_to(photo_folder.resolve())
            except OSError:
                inside_library = False
            if inside_library:
                self._mw.show_toast(
                    "Choose a destination outside your photo folder so exported copies "
                    "aren't scanned again.",
                    kind="error",
                    duration_ms=6000,
                )
                return
        self._completed_once = False
        self._dest_folder = Path(folder)
        self._dest_lbl.setText(folder)
        self._dest_lbl.setToolTip(folder)
        self._dest_lbl.setProperty("role", "primary")
        self._dest_lbl.style().unpolish(self._dest_lbl)
        self._dest_lbl.style().polish(self._dest_lbl)
        self._update_controls()

    def _update_controls(self) -> None:
        if self._running:
            self._start_btn.setEnabled(False)
            self._choose_dest_btn.setEnabled(False)
            self._cancel_btn.setVisible(True)
            self._cancel_btn.setEnabled(True)
            return

        self._cancel_btn.setVisible(False)
        self._choose_dest_btn.setEnabled(True)
        self._start_btn.setText("Export again" if self._completed_once else "Start export")
        has_dest = self._dest_folder is not None
        if self._rb_selected_people.isChecked():
            has_people = bool(self._selected_person_ids())
            has_extras = (
                self._cb_group.isChecked()
                or self._cb_unknown.isChecked()
                or self._cb_docs.isChecked()
            )
            valid_sel = has_people or has_extras
        else:
            valid_sel = True

        self._start_btn.setEnabled(has_dest and valid_sel)
        if not has_dest:
            self._summary_lbl.setText("Choose a destination folder above, then start exporting.")
        elif not valid_sel:
            self._summary_lbl.setText("Select at least one person or folder to export.")
        else:
            n = self._estimate_export_count()
            self._summary_lbl.setText(
                f"Ready to export {_photos_phrase(n)} to {self._dest_folder.name}"
            )

    def _start_export(self) -> None:
        if self._running or self._dest_folder is None or self._mw.data_folder is None:
            return
        from autosorter.core.export_worker import ExportWorker

        # Never overwrite the only reference to a running QThread: park it instead, and
        # refuse to start while a previous export is still stopping.
        _prune_retired_workers()
        if self._worker is not None:
            if self._worker.isRunning():
                _RETIRED_EXPORT_WORKERS.append(self._worker)
            elif isValid(self._worker):
                self._worker.deleteLater()
            self._worker = None
        if any(isValid(w) and w.isRunning() for w in _RETIRED_EXPORT_WORKERS):
            self._mw.show_toast("The previous export is still stopping. Please try again in a moment.")
            return

        self._running = True
        self._progress.setRange(0, 0)
        self._progress.setVisible(True)
        self._progress_count_lbl.setText("")
        self._progress_count_lbl.setVisible(True)
        self._progress_detail.setText("Preparing export...")
        self._progress_detail.setVisible(True)
        self._summary_lbl.setText(f"Exporting to {self._dest_folder.name}...")
        self._update_controls()

        self._worker = ExportWorker(
            data_folder=self._mw.data_folder,
            export_root=self._dest_folder,
            person_ids=self._selected_person_ids(),
            include_group=self._cb_group.isChecked(),
            include_unknown=self._cb_unknown.isChecked(),
            include_docs=self._cb_docs.isChecked(),
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _cancel_export(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
            self._cancel_btn.setEnabled(False)
            self._progress_detail.setText("Stopping after current photo...")

    def _on_progress(self, done: int, total: int, _detail: str) -> None:
        if total > 0:
            self._progress.setRange(0, total)
            self._progress.setValue(done)
            self._progress_count_lbl.setText(f"{done:,} of {total:,}")
            self._progress_detail.setText(
                f"Copying {done:,} of {total:,} photo{'' if total == 1 else 's'}"
            )
        else:
            self._progress_count_lbl.setText(f"{done:,}")
            self._progress_detail.setText(f"Copying {_photos_phrase(done)}")

    def _on_finished(self, result: dict) -> None:
        self._running = False
        self._progress.setVisible(False)
        self._progress_count_lbl.setVisible(False)
        self._progress_detail.setVisible(False)
        self._cleanup_worker()

        copied = int(result.get("files_copied", 0))
        failed = int(result.get("files_failed", 0))
        dest_path = self._dest_folder
        dest_name = dest_path.name if dest_path else "destination"
        cancelled = bool(result.get("cancelled"))
        self._completed_once = not cancelled
        self._update_controls()

        if cancelled:
            self._summary_lbl.setText(f"Export cancelled ({_photos_phrase(copied)} copied).")
            self._mw.show_toast("Export cancelled.")
        elif failed:
            self._summary_lbl.setText(
                f"{_photos_phrase(copied)} saved to {dest_name}, but {_photos_phrase(failed)} could "
                "not be copied. Close any program using them, then export again."
            )
            self._mw.show_toast(
                f"{_photos_phrase(failed)} could not be exported.", kind="error", duration_ms=8000
            )
        else:
            self._summary_lbl.setText(
                f"Export complete — {_photos_phrase(copied)} saved to {dest_name}."
            )
            open_cb = (
                (lambda p=dest_path: QDesktopServices.openUrl(QUrl.fromLocalFile(str(p))))
                if dest_path is not None
                else None
            )
            self._mw.show_toast(
                f"Exported {_photos_phrase(copied)} to \"{dest_name}\".",
                duration_ms=6000,
                undo_callback=open_cb,
                action_text="Open folder",
            )

    def _on_error(self, message: str) -> None:
        self._running = False
        self._progress.setVisible(False)
        self._progress_count_lbl.setVisible(False)
        self._progress_detail.setVisible(False)
        self._cleanup_worker()
        self._update_controls()
        friendly = _friendly_export_error(message)
        self._summary_lbl.setText(friendly)
        self._mw.show_toast(friendly, kind="error", duration_ms=6000)

    def _cleanup_worker(self, timeout_ms: int = 2000) -> bool:
        """Wait for the export thread and release it; returns True if it has stopped.

        If it is still running after ``timeout_ms`` (e.g. a large file copy in progress -- the
        worker only checks for cancellation between files) it is NOT terminated and its
        reference is NOT dropped: it is parked in the retired registry until it finishes.
        """
        worker = self._worker
        if worker is None:
            return True
        for sig, slot in (
            (worker.progress, self._on_progress),
            (worker.finished, self._on_finished),
            (worker.error, self._on_error),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        stopped = (not worker.isRunning()) or worker.wait(timeout_ms)
        self._worker = None
        if stopped:
            if isValid(worker):
                worker.deleteLater()
            return True
        log.warning("Export worker did not stop within %d ms; keeping it until it finishes", timeout_ms)
        _RETIRED_EXPORT_WORKERS.append(worker)
        return False
