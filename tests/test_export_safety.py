"""Exports must be complete, undamaged, free of duplicates, and contain only what was asked for."""
import ctypes
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

import autosorter.core.export as export_mod
from autosorter.app.main_window import MainWindow
from autosorter.core.db import Database
from autosorter.core.export import export_library
from autosorter.core.export_worker import ExportWorker


PEOPLE_ONLY = dict(include_group=False, include_unknown=False, include_docs=False)


@pytest.fixture
def lib(tmp_path):
    """add(person_id, relative_path, content) registers a real file as a photo of that person."""
    class Lib:
        db = Database(tmp_path / "data" / "library.db")
        data = tmp_path / "data"
        out = tmp_path / "out"

        def add(self, person_id, rel, content):
            src = tmp_path / "src" / rel
            src.parent.mkdir(parents=True, exist_ok=True)
            src.write_bytes(content)
            image_id = self.db.upsert_image(str(src), len(content), 1.0, status="processed")
            face_id = self.db.insert_face(image_id, 0, 0, 9, 9, 0.9)
            self.db.assign_face_to_person(face_id, person_id)
            return src

        def export(self, **kwargs):
            return export_library(self.db, self.out, **{**PEOPLE_ONLY, **kwargs})

        def exported(self):
            return {
                p.relative_to(self.out).as_posix(): p.read_bytes()
                for p in self.out.rglob("*")
                if p.is_file() and p.name != export_mod.MANIFEST_NAME
            }

    lb = Lib()
    yield lb
    lb.db.close()


@pytest.mark.parametrize("manifest_lost", [False, True])
def test_repeated_export_adds_no_duplicates(lib, manifest_lost):
    alex = lib.db.insert_person("Alex", None)
    lib.add(alex, "a/IMG_1.jpg", b"A" * 10)
    lib.add(alex, "b/IMG_1.jpg", b"B" * 20)
    assert lib.export()["files_copied"] == 2
    first = lib.exported()
    for _ in range(2):
        if manifest_lost:
            (lib.out / export_mod.MANIFEST_NAME).write_text("{broken")
        result = lib.export()
        assert (result["files_copied"], result["files_skipped"]) == (0, 2)
    assert lib.exported() == first


def test_same_name_and_size_but_different_photos_are_both_exported(lib):
    alex = lib.db.insert_person("Alex", None)
    lib.add(alex, "a/DSC1.arw", b"A" * 50)
    lib.add(alex, "b/DSC1.arw", b"B" * 50)
    assert lib.export()["files_copied"] == 2
    assert sorted(lib.exported().values()) == [b"A" * 50, b"B" * 50]


def test_people_with_the_same_name_get_separate_stable_folders(lib):
    first = lib.db.insert_person("Alex", None)
    second = lib.db.insert_person("alex", None)
    lib.add(first, "1.jpg", b"1")
    lib.add(second, "2.jpg", b"22")
    lib.export(person_ids=[second])
    assert set(lib.exported()) == {"alex (2)/2.jpg"}
    lib.export()
    assert set(lib.exported()) == {"Alex/1.jpg", "alex (2)/2.jpg"}


def test_person_named_like_a_special_folder_is_kept_apart(lib):
    lib.add(lib.db.insert_person("Unknown", None), "1.jpg", b"1")
    lib.export()
    assert set(lib.exported()) == {"Unknown (2)/1.jpg"}


def test_one_unreadable_photo_does_not_stop_the_export(lib, monkeypatch):
    alex = lib.db.insert_person("Alex", None)
    for name in "abcd":
        lib.add(alex, f"{name}.jpg", name.encode())
    real = shutil.copy2

    def copy2(src, dst):
        if src.endswith("c.jpg"):
            raise PermissionError(13, "in use")
        return real(src, dst)

    monkeypatch.setattr(export_mod.shutil, "copy2", copy2)
    result = lib.export()
    assert (result["files_copied"], result["files_failed"]) == (3, 1)
    assert [Path(p).name for p in result["failed_files"]] == ["c.jpg"]

    monkeypatch.setattr(export_mod.shutil, "copy2", real)
    assert lib.export()["files_copied"] == 1
    assert len(lib.exported()) == 4


def test_interrupted_copy_never_looks_finished(lib, monkeypatch):
    alex = lib.db.insert_person("Alex", None)
    lib.add(alex, "a.jpg", b"good photo")
    folder = lib.out / "Alex"

    def killed_midway(src, dst):
        Path(dst).write_bytes(b"\0" * 10)  # Windows reserves the full size first
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(export_mod.shutil, "copy2", killed_midway)
        with pytest.raises(KeyboardInterrupt):
            lib.export()
    assert not (folder / "a.jpg").exists()

    # A hard kill skips the cleanup too, and leaves a (possibly read-only) .part file behind
    part = folder / "a.jpg.part"
    part.write_bytes(b"\0" * 10)
    os.chmod(part, stat.S_IREAD)
    lib.export()
    assert lib.exported() == {"Alex/a.jpg": b"good photo"}


def test_damaged_copy_from_an_older_version_is_not_trusted(lib):
    alex = lib.db.insert_person("Alex", None)
    lib.add(alex, "a.jpg", b"good photo")
    (lib.out / "Alex").mkdir(parents=True)
    (lib.out / "Alex" / "a.jpg").write_bytes(b"\0" * 10)
    lib.export()
    assert b"good photo" in lib.exported().values()


def test_full_disk_stops_the_export(lib, monkeypatch):
    alex = lib.db.insert_person("Alex", None)
    lib.add(alex, "a.jpg", b"a")

    def disk_full(src, dst):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(export_mod.shutil, "copy2", disk_full)
    with pytest.raises(OSError, match="No space"):
        lib.export()


def test_manifest_does_not_reveal_source_folders(lib):
    lib.add(lib.db.insert_person("Alex", None), "private folder/a.jpg", b"a")
    lib.export()
    assert "private folder" not in (lib.out / export_mod.MANIFEST_NAME).read_text(encoding="utf-8")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file locking")
def test_export_worker_survives_locked_file_and_releases_database(lib):
    alex = lib.db.insert_person("Alex", None)
    locked = lib.add(alex, "a.jpg", b"a")
    lib.add(alex, "b.jpg", b"b")
    lib.db.close()

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.CreateFileW.restype = ctypes.c_void_p
    handle = kernel32.CreateFileW(str(locked), 0x80000000, 0, None, 3, 0, None)
    results, errors = [], []
    worker = ExportWorker(lib.data, lib.out, **PEOPLE_ONLY)
    worker.finished.connect(results.append)
    worker.error.connect(errors.append)
    try:
        worker.run()
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))

    assert errors == [] and results[0]["files_failed"] == 1
    assert lib.exported() == {"Alex/b.jpg": b"b"}
    (lib.data / "library.db").rename(lib.data / "moved.db")  # fails if a handle is still open


@pytest.fixture
def _app():
    return QApplication.instance() or QApplication([])


def test_hidden_people_are_not_exported_by_all_people(_app, tmp_path):
    photos = tmp_path / "photos"
    photos.mkdir()
    with Database(photos / ".autosorter" / "library.db") as db:
        ids = {}
        for name in ("Mum", "Ex"):
            src = photos / f"{name}.jpg"
            src.write_bytes(name.encode())
            image_id = db.upsert_image(str(src), 1, 1.0, status="processed")
            db.update_thumb(image_id, str(src), 9, 9)
            ids[name] = db.insert_person(name, None, name_is_user_set=1)
            db.assign_face_to_person(db.insert_face(image_id, 0, 0, 9, 9, 0.9), ids[name])
        for person_id in ids.values():
            db.recompute_person_centroid(person_id)

    win = MainWindow()
    win.set_photo_folder(photos)
    win.collections_store.hide_person(ids["Ex"], "Ex", [])
    win.navigate_to("export")
    page = win._pages["export"]
    page.refresh()
    assert page._rb_all_people.isChecked()
    assert page._selected_person_ids() == [ids["Mum"]]
