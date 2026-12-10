"""
Export page — 3 quiet steps (What to export, Where, Go) with background progress,
cancellation, and a completion toast.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from PySide6.QtCore import Qt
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

from autosorter.app.widgets import ElidedLabel, EmptyStateWidget, PageHeader, person_label_map
from autosorter.core.db import Database
from autosorter.core.export_worker import ExportWorker

if TYPE_CHECKING:
    from autosorter.app.main_window import MainWindow

log = logging.getLogger(__name__)


def _divider() -> QFrame:
    d = QFrame()
    d.setObjectName("SectionDivider")
    d.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
    d.setFrameShape(QFrame.Shape.NoFrame)
    d.setFixedHeight(1)
    return d


class ExportPage(QWidget):
    """Three-step offline library exporter."""

    def __init__(self, main_window: "MainWindow", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._mw = main_window
        self._dest_folder: Optional[Path] = None
        self._worker: Optional[ExportWorker] = None
        self._running = False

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
        self._people_list.setMaximumWidth(460)
        self._people_list.setMaximumHeight(168)
        self._people_list.itemChanged.connect(lambda _it: self._update_controls())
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
            cb.toggled.connect(self._update_controls)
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
        self._dest_lbl = ElidedLabel("No destination folder chosen")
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
        lay.addWidget(_divider())

        # ---- Step 3: Go ----
        s3 = QVBoxLayout()
        s3.setSpacing(10)
        h3 = QLabel("3. Export")
        h3.setProperty("role", "sectionTitle")
        s3.addWidget(h3)

        self._summary_lbl = QLabel("Choose a destination folder above, then start exporting.")
        self._summary_lbl.setProperty("role", "secondary")
        s3.addWidget(self._summary_lbl)

        self._progress = QProgressBar()
        self._progress.setMaximumWidth(520)
        self._progress.setVisible(False)
        s3.addWidget(self._progress)

        self._progress_detail = ElidedLabel("")
        self._progress_detail.setProperty("role", "caption")
        self._progress_detail.setVisible(False)
        s3.addWidget(self._progress_detail)

        act_row = QHBoxLayout()
        act_row.setSpacing(10)
        self._start_btn = QPushButton("Start export")
        self._start_btn.setProperty("variant", "primary")
        self._start_btn.setToolTip("Copy selected photos into organized folders")
        self._start_btn.clicked.connect(self._start_export)
        act_row.addWidget(self._start_btn)

        self._cancel_btn = QPushButton("Cancel")
        self._cancel_btn.setToolTip("Stop export after the current file")
        self._cancel_btn.setVisible(False)
        self._cancel_btn.clicked.connect(self._cancel_export)
        act_row.addWidget(self._cancel_btn)

        act_row.addStretch(1)
        s3.addLayout(act_row)

        lay.addLayout(s3)
        lay.addStretch(1)

        self._scroll.setWidget(body)
        root.addWidget(self._scroll, stretch=1)

    # ==================================================================
    # Lifecycle & People Population
    # ==================================================================

    def on_folder_changed(self) -> None:
        self.refresh()

    def refresh(self) -> None:
        data_folder = self._mw.data_folder
        if data_folder is None or not (data_folder / "library.db").is_file():
            self._empty.setVisible(True)
            self._scroll.setVisible(False)
            self._header.set_count("")
            return

        persons: list = []
        img_count = 0
        try:
            with Database(data_folder / "library.db") as db:
                img_count = len(db.get_all_images_with_thumbs())
                persons = db.get_all_persons()
        except Exception:
            log.exception("Failed loading Export page data")

        if img_count == 0:
            self._empty.setVisible(True)
            self._scroll.setVisible(False)
            self._header.set_count("")
            return

        self._empty.setVisible(False)
        self._scroll.setVisible(True)
        self._header.set_count(f"{img_count:,} photo{'' if img_count == 1 else 's'} available")

        # Populate checkable people list using consistent naming scheme
        visible_persons, _ = self._mw.collections_store.filter_visible_persons(persons)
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

    # ==================================================================
    # Controls & Export Worker
    # ==================================================================

    def _on_people_mode_changed(self) -> None:
        self._people_box.setVisible(self._rb_selected_people.isChecked())
        self._update_controls()

    def _select_all_people(self) -> None:
        for i in range(self._people_list.count()):
            self._people_list.item(i).setCheckState(Qt.CheckState.Checked)
        self._update_controls()

    def _deselect_all_people(self) -> None:
        for i in range(self._people_list.count()):
            self._people_list.item(i).setCheckState(Qt.CheckState.Unchecked)
        self._update_controls()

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

    def _start_export(self) -> None:
        if self._running or self._dest_folder is None or self._mw.data_folder is None:
            return

        self._running = True
        self._progress.setRange(0, 0)
        self._progress.setVisible(True)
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
            self._progress_detail.setText("Cancelling after current file...")

    def _on_progress(self, done: int, total: int, detail: str) -> None:
        if total > 0:
            self._progress.setRange(0, total)
            self._progress.setValue(done)
        self._progress_detail.setText(detail or f"Exported {done} of {total} files")

    def _on_finished(self, result: dict) -> None:
        self._running = False
        self._progress.setVisible(False)
        self._progress_detail.setVisible(False)
        self._cleanup_worker()
        self._update_controls()

        copied = int(result.get("files_copied", 0))
        dest_name = self._dest_folder.name if self._dest_folder else "destination"
        if result.get("cancelled"):
            self._summary_lbl.setText(f"Export cancelled ({copied} file(s) copied).")
            self._mw.show_toast("Export cancelled.")
        else:
            self._summary_lbl.setText(f"Export complete — {copied:,} file(s) saved to {dest_name}.")
            self._mw.show_toast(f"Exported {copied:,} file(s) to \"{dest_name}\".")

    def _on_error(self, message: str) -> None:
        self._running = False
        self._progress.setVisible(False)
        self._progress_detail.setVisible(False)
        self._cleanup_worker()
        self._update_controls()
        self._summary_lbl.setText(f"Export stopped: {message}")
        self._mw.show_toast(f"Export failed: {message}", kind="error")

    def _cleanup_worker(self) -> None:
        if self._worker is not None:
            try:
                self._worker.wait(2000)
            except Exception:
                pass
            self._worker.deleteLater()
            self._worker = None
