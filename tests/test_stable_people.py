"""Covers the user picked, and unnamed people, must survive scans and corrections."""
import sqlite3

import numpy as np
import pytest

from autosorter.core.db import Database
from autosorter.core.graph_cluster import run_graph_clustering


class Lib:
    def __init__(self, path):
        self.db = Database(path)
        self.rng = np.random.default_rng(3)
        self.base = {}

    def add(self, who, n=1, quality=0.5):
        base = self.base.setdefault(who, self.rng.normal(size=128))
        ids = []
        for _ in range(n):
            v = base + self.rng.normal(0, 0.02, 128)
            number = self.db.count_images()
            image_id = self.db.upsert_image(f"/{number}.jpg", 1, 1.0, status="processed")
            face_id = self.db.insert_face(image_id, 0, 0, 50, 50, 0.99, quality=quality)
            self.db.update_embedding(face_id, (v / np.linalg.norm(v)).astype(np.float32).tobytes())
            ids.append(face_id)
        return ids

    def person_of(self, face_id):
        return self.db.get_face_by_id(face_id)["person_id"]

    def cover_of(self, person_id):
        return self.db.get_person_by_id(person_id)["cover_face_id"]


@pytest.fixture
def lib(tmp_path):
    lb = Lib(tmp_path / "t.db")
    yield lb
    lb.db.close()


def test_picked_cover_survives_corrections_and_scans(lib):
    faces = lib.add("A", 6)
    run_graph_clustering(lib.db)
    pid = lib.person_of(faces[0])
    lib.db.update_person_cover(pid, faces[4], user_set=True)
    lib.db.rename_person(pid, "Mum")

    better = lib.add("A", 1, quality=0.99)[0]
    lib.db.reassign_face(better, pid)
    assert lib.cover_of(pid) == faces[4]
    lib.db.unassign_face(faces[1])
    assert lib.cover_of(pid) == faces[4]
    run_graph_clustering(lib.db)
    assert lib.cover_of(pid) == faces[4]


def test_cover_becomes_automatic_again_when_the_picked_face_leaves(lib):
    faces = lib.add("A", 4)
    best = lib.add("A", 1, quality=0.99)[0]
    run_graph_clustering(lib.db)
    pid = lib.person_of(best)
    lib.db.update_person_cover(pid, faces[0], user_set=True)
    lib.db.unassign_face(faces[0])
    assert lib.cover_of(pid) == best
    assert lib.db.get_person_by_id(pid)["cover_is_user_set"] == 0


def test_libraries_from_the_previous_version_are_upgraded(tmp_path):
    path = tmp_path / "old.db"
    Database(path).close()
    raw = sqlite3.connect(path)
    raw.execute("ALTER TABLE persons DROP COLUMN cover_is_user_set")
    raw.execute("INSERT INTO persons (display_name, cover_face_id) VALUES ('Mum', 7)")
    raw.execute("PRAGMA user_version = 2")
    raw.commit()
    raw.close()
    for _ in range(2):
        with Database(path) as db:
            person = db.get_all_persons()[0]
            assert (person["display_name"], person["cover_is_user_set"]) == ("Mum", 0)
