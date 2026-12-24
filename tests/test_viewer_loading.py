"""The photo viewer must not freeze while a large photo is being decoded."""
import threading
import time

import numpy as np
import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

import autosorter.app.photo_viewer as pv


def _wait(condition, seconds=10):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "timed out"
        QApplication.processEvents()
        time.sleep(0.002)


@pytest.fixture
def viewer(tmp_path, monkeypatch):
    """(function that opens a viewer on six 800x600 photos, paths decoded so far, gate)."""
    QApplication.instance() or QApplication([])
    rows = []
    for k in range(6):
        path, thumb = tmp_path / f"{k}.jpg", tmp_path / f"t{k}.jpg"
        Image.new("RGB", (800, 600), (40 * k, 90, 90)).save(path)
        Image.new("RGB", (256, 192), (40 * k, 90, 90)).save(thumb)
        rows.append({"id": k + 1, "path": str(path), "thumb_path": str(thumb),
                     "width": 800, "height": 600, "sha256": None, "taken_at": None})
    decoded, gate = [], threading.Event()
    real = pv._read_image_safe

    def slow(path):
        assert threading.current_thread() is not threading.main_thread()
        decoded.append(path)
        assert gate.wait(10)
        return real(path)

    monkeypatch.setattr(pv, "_read_image_safe", slow)
    opened = []

    def open_viewer(index=0):
        v = pv.PhotoViewer(rows[index]["path"], [], image_list=rows)
        v.resize(700, 600)
        v.show()
        opened.append(v)
        QApplication.processEvents()  # let the window lay itself out
        return v

    yield open_viewer, rows, decoded, gate
    gate.set()
    for v in opened:
        v.close()


def _loaded(v):
    return not v._decode_timer.isActive()


def test_thumbnail_is_shown_first_with_the_same_layout(viewer):
    open_viewer, _rows, _decoded, gate = viewer
    v = open_viewer()
    assert v._raw_pixmap.width() == 256
    zoom, size = v._zoom_factor, v._canvas.size()
    gate.set()
    _wait(lambda: _loaded(v))
    assert v._raw_pixmap.width() == 800
    assert v._zoom_factor == pytest.approx(zoom, rel=0.01)
    assert abs(v._canvas.width() - size.width()) <= 2


def test_zoom_chosen_while_loading_is_kept(viewer):
    open_viewer, _rows, _decoded, gate = viewer
    v = open_viewer()
    v._adjust_zoom(1.5)
    zoom, size = v._zoom_factor, v._canvas.size()
    gate.set()
    _wait(lambda: _loaded(v))
    assert (v._zoom_factor, v._canvas.size()) == (zoom, size)


def test_next_photo_is_ready_and_only_that_one(viewer):
    open_viewer, rows, decoded, gate = viewer
    gate.set()
    v = open_viewer(2)
    _wait(lambda: _loaded(v) and rows[3]["path"] in decoded)
    v._step(-1)
    _wait(lambda: _loaded(v) and rows[0]["path"] in decoded)  # now going backwards
    assert set(v._decoding) == {rows[0]["path"]}


def test_photos_skipped_quickly_are_not_decoded(viewer):
    open_viewer, rows, decoded, gate = viewer
    v = open_viewer()
    _wait(lambda: decoded)
    for _ in range(5):
        v._step(1)
    gate.set()
    _wait(lambda: _loaded(v))
    assert v._raw_pixmap.toImage().pixelColor(400, 300).red() == pytest.approx(200, abs=4)
    assert len(decoded) <= 3  # both threads were busy at first, then the last photo
    assert rows[5]["path"] in decoded


def test_photo_that_cannot_be_read(viewer, monkeypatch):
    open_viewer, _rows, _decoded, _gate = viewer
    monkeypatch.setattr(pv, "_read_image_safe", lambda path: None)
    v = open_viewer()
    _wait(lambda: _loaded(v))
    assert v._canvas.text() == "Could not load image"


def test_closing_while_loading(viewer):
    open_viewer, _rows, decoded, gate = viewer
    v = open_viewer()
    _wait(lambda: decoded)
    v.close()
    gate.set()
    end = time.monotonic() + 0.1
    while time.monotonic() < end:
        QApplication.processEvents()
    assert not v._decoding


def test_picture_colours_are_right(tmp_path):
    Image.new("RGB", (33, 20), (200, 100, 20)).save(tmp_path / "a.png")
    color = pv._decode_photo(str(tmp_path / "a.png")).pixelColor(5, 5)
    assert np.allclose(color.getRgb()[:3], (200, 100, 20), atol=1)
