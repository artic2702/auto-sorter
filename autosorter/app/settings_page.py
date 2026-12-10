"""
Settings page — Theme (Follow system / Light / Dark), Speed mode (Quiet / Normal / Fast),
Photo & Data folders, and Hidden people management with Restore.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from autosorter.app.theme import ThemeManager, get_theme_manager
from autosorter.app.widgets import ElidedLabel, PageHeader
from autosorter.core.perf import SpeedMode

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


class SettingsPage(QWidget):
    """Calm Settings page organized in flat hairline-separated sections."""

    def __init__(self, main_window: "MainWindow", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._mw = main_window
        self._build_ui()
        get_theme_manager().theme_changed.connect(self._on_theme_changed)
        self.refresh()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 18, 24, 20)
        root.setSpacing(14)

        self._header = PageHeader("Settings")
        root.addWidget(self._header)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        body = QWidget()
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 4, 0, 12)
        lay.setSpacing(20)

        # ---- 1. Appearance ----
        s_theme = QVBoxLayout()
        s_theme.setSpacing(8)
        h_theme = QLabel("Appearance")
        h_theme.setProperty("role", "sectionTitle")
        s_theme.addWidget(h_theme)

        theme_desc = QLabel("Switch between light, dark, or match your Windows setting.")
        theme_desc.setProperty("role", "secondary")
        s_theme.addWidget(theme_desc)

        self._rb_system = QRadioButton("Follow system")
        self._rb_light = QRadioButton("Light")
        self._rb_dark = QRadioButton("Dark")
        self._theme_grp = QButtonGroup(self)
        self._theme_grp.addButton(self._rb_system)
        self._theme_grp.addButton(self._rb_light)
        self._theme_grp.addButton(self._rb_dark)

        self._rb_system.toggled.connect(
            lambda on: on and self._set_theme(ThemeManager.PREF_SYSTEM)
        )
        self._rb_light.toggled.connect(
            lambda on: on and self._set_theme(ThemeManager.PREF_LIGHT)
        )
        self._rb_dark.toggled.connect(
            lambda on: on and self._set_theme(ThemeManager.PREF_DARK)
        )

        theme_row = QHBoxLayout()
        theme_row.setSpacing(20)
        theme_row.addWidget(self._rb_system)
        theme_row.addWidget(self._rb_light)
        theme_row.addWidget(self._rb_dark)
        theme_row.addStretch(1)
        s_theme.addLayout(theme_row)

        lay.addLayout(s_theme)
        lay.addWidget(_divider())

        # ---- 2. Performance ----
        s_perf = QVBoxLayout()
        s_perf.setSpacing(8)
        h_perf = QLabel("Scan speed")
        h_perf.setProperty("role", "sectionTitle")
        s_perf.addWidget(h_perf)

        perf_desc = QLabel("Controls how much CPU Auto-Sorter uses while scanning photos.")
        perf_desc.setProperty("role", "secondary")
        s_perf.addWidget(perf_desc)

        self._rb_quiet = QRadioButton("Quiet — lowest CPU and battery usage")
        self._rb_normal = QRadioButton("Normal — balanced background speed")
        self._rb_fast = QRadioButton("Fast — maximum throughput for large imports")
        self._speed_grp = QButtonGroup(self)
        self._speed_grp.addButton(self._rb_quiet)
        self._speed_grp.addButton(self._rb_normal)
        self._speed_grp.addButton(self._rb_fast)

        self._rb_quiet.toggled.connect(lambda on: on and self._set_speed(SpeedMode.QUIET))
        self._rb_normal.toggled.connect(lambda on: on and self._set_speed(SpeedMode.NORMAL))
        self._rb_fast.toggled.connect(lambda on: on and self._set_speed(SpeedMode.FAST))

        for rb in (self._rb_quiet, self._rb_normal, self._rb_fast):
            s_perf.addWidget(rb)

        lay.addLayout(s_perf)
        lay.addWidget(_divider())

        # ---- 3. Folders ----
        s_folders = QVBoxLayout()
        s_folders.setSpacing(10)
        h_folders = QLabel("Folders")
        h_folders.setProperty("role", "sectionTitle")
        s_folders.addWidget(h_folders)

        # Photo folder row
        self._photo_row_w = QWidget()
        p_row = QHBoxLayout(self._photo_row_w)
        p_row.setContentsMargins(0, 0, 0, 0)
        p_row.setSpacing(12)
        p_title = QLabel("Photo folder")
        p_title.setMinimumWidth(100)
        p_row.addWidget(p_title)
        self._photo_folder_lbl = ElidedLabel("Not selected", Qt.TextElideMode.ElideMiddle)
        self._photo_folder_lbl.setProperty("role", "secondary")
        self._photo_folder_lbl.setMaximumWidth(460)
        p_row.addWidget(self._photo_folder_lbl, stretch=1)
        self._change_photo_btn = QPushButton("Change...")
        self._change_photo_btn.setToolTip("Choose photo library folder")
        self._change_photo_btn.clicked.connect(self._mw._pick_photo_folder)
        p_row.addWidget(self._change_photo_btn)
        p_row.addStretch(1)
        s_folders.addWidget(self._photo_row_w)

        # Data folder row
        self._data_row_w = QWidget()
        d_row = QHBoxLayout(self._data_row_w)
        d_row.setContentsMargins(0, 0, 0, 0)
        d_row.setSpacing(12)
        d_title = QLabel("Data folder")
        d_title.setMinimumWidth(100)
        d_row.addWidget(d_title)
        self._data_folder_lbl = ElidedLabel(
            "Stored in .autosorter inside photo folder", Qt.TextElideMode.ElideMiddle
        )
        self._data_folder_lbl.setProperty("role", "secondary")
        self._data_folder_lbl.setMaximumWidth(460)
        d_row.addWidget(self._data_folder_lbl, stretch=1)
        self._change_data_btn = QPushButton("Change...")
        self._change_data_btn.setToolTip("Choose where the index database and thumbnails live")
        self._change_data_btn.clicked.connect(self._mw._pick_data_folder)
        d_row.addWidget(self._change_data_btn)
        d_row.addStretch(1)
        s_folders.addWidget(self._data_row_w)

        lay.addLayout(s_folders)
        lay.addWidget(_divider())

        # ---- 4. Hidden people ----
        s_hidden = QVBoxLayout()
        s_hidden.setSpacing(8)
        h_hidden = QLabel("Hidden people")
        h_hidden.setProperty("role", "sectionTitle")
        s_hidden.addWidget(h_hidden)

        self._hidden_empty_lbl = QLabel("No hidden people.")
        self._hidden_empty_lbl.setProperty("role", "secondary")
        s_hidden.addWidget(self._hidden_empty_lbl)

        self._hidden_list_box = QWidget()
        self._hidden_list_lay = QVBoxLayout(self._hidden_list_box)
        self._hidden_list_lay.setContentsMargins(0, 0, 0, 0)
        self._hidden_list_lay.setSpacing(6)
        s_hidden.addWidget(self._hidden_list_box)

        lay.addLayout(s_hidden)
        lay.addStretch(1)

        scroll.setWidget(body)
        root.addWidget(scroll, stretch=1)

    # ==================================================================
    # State Sync & Actions
    # ==================================================================

    def on_folder_changed(self) -> None:
        self.refresh()

    def _sync_theme_radios(self) -> None:
        pref = get_theme_manager().preference
        for rb, key in (
            (self._rb_system, ThemeManager.PREF_SYSTEM),
            (self._rb_light, ThemeManager.PREF_LIGHT),
            (self._rb_dark, ThemeManager.PREF_DARK),
        ):
            rb.blockSignals(True)
            rb.setChecked(pref == key)
            rb.blockSignals(False)

    def _on_theme_changed(self, _tokens) -> None:
        self._sync_theme_radios()

    def refresh(self) -> None:
        self._sync_theme_radios()

        # Sync speed radio
        mode = self._mw.speed_mode
        for rb, val in (
            (self._rb_quiet, SpeedMode.QUIET),
            (self._rb_normal, SpeedMode.NORMAL),
            (self._rb_fast, SpeedMode.FAST),
        ):
            rb.blockSignals(True)
            rb.setChecked(mode == val)
            rb.blockSignals(False)

        # Sync folders with full path tooltips
        pf = self._mw.photo_folder
        df = self._mw.data_folder
        if pf is not None:
            self._photo_folder_lbl.setText(str(pf))
            self._photo_folder_lbl.setToolTip(str(pf))
            self._photo_row_w.setToolTip(str(pf))
        else:
            self._photo_folder_lbl.setText("Not selected")
            self._photo_folder_lbl.setToolTip("No photo folder selected")
            self._photo_row_w.setToolTip("No photo folder selected")

        if df is not None:
            self._data_folder_lbl.setText(str(df))
            self._data_folder_lbl.setToolTip(str(df))
            self._data_row_w.setToolTip(str(df))
        else:
            self._data_folder_lbl.setText("Stored in .autosorter inside photo folder")
            self._data_folder_lbl.setToolTip("")
            self._data_row_w.setToolTip("")

        # Sync hidden people
        self._rebuild_hidden_people()

    def _rebuild_hidden_people(self) -> None:
        while self._hidden_list_lay.count():
            w = self._hidden_list_lay.takeAt(0).widget()
            if w is not None:
                w.deleteLater()

        hidden = self._mw.collections_store.list_hidden_people()
        self._hidden_empty_lbl.setVisible(len(hidden) == 0)
        self._hidden_list_box.setVisible(len(hidden) > 0)

        for info in hidden:
            pid = info.get("person_id")
            name = info.get("display_name") or f"Person #{pid}"
            row_w = QWidget()
            rl = QHBoxLayout(row_w)
            rl.setContentsMargins(0, 2, 0, 2)
            rl.setSpacing(10)

            lbl = ElidedLabel(name)
            lbl.setSizePolicy(
                lbl.sizePolicy().Policy.Maximum,
                lbl.sizePolicy().Policy.Preferred,
            )
            lbl.setMaximumWidth(280)
            rl.addWidget(lbl)

            btn = QPushButton("Restore")
            btn.setToolTip(f"Show {name} in People again")
            btn.clicked.connect(
                lambda _=False, p_id=pid, nm=name: self._restore_person(p_id, nm)
            )
            rl.addWidget(btn)
            rl.addStretch(1)
            self._hidden_list_lay.addWidget(row_w)

    def _set_theme(self, pref: str) -> None:
        get_theme_manager().set_preference(pref)

    def _set_speed(self, mode: SpeedMode) -> None:
        self._mw.set_speed_mode(mode)

    def _restore_person(self, person_id: int, name: str) -> None:
        self._mw.collections_store.unhide_person(person_id)
        self._mw._update_library_summary()
        self._rebuild_hidden_people()
        if "people" in self._mw._pages:
            self._mw._pages["people"].refresh()
        self._mw.show_toast(f"Restored {name} to People.")
