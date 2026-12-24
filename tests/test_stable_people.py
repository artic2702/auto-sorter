"""Covers the user picked, and unnamed people, must survive scans and corrections."""
import sqlite3

import numpy as np
import pytest

from autosorter.core.db import Database
from autosorter.core.graph_cluster import _continued_person, run_graph_clustering
from autosorter.core.pipeline_worker import PipelineWorker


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


def _people(db):
    return {p["id"]: p["display_name"] for p in db.get_all_persons()}


def test_unnamed_people_stay_the_same_when_photos_are_added(lib):
    faces = {who: lib.add(who, 6) for who in "ABC"}
    run_graph_clustering(lib.db)
    before = _people(lib.db)
    owner = {who: lib.person_of(ids[0]) for who, ids in faces.items()}
    lib.db.update_person_cover(owner["B"], faces["B"][2], user_set=True)

    added = lib.add("A", 3)
    new = lib.add("D", 6)
    run_graph_clustering(lib.db)

    assert {who: lib.person_of(ids[0]) for who, ids in faces.items()} == owner
    assert {lib.person_of(f) for f in added} == {owner["A"]}
    assert lib.db.get_person_by_id(owner["A"])["face_count"] == 9
    assert lib.cover_of(owner["B"]) == faces["B"][2]
    after = _people(lib.db)
    assert {pid: after[pid] for pid in before} == before
    assert set(after) - set(before) == {lib.person_of(new[0])}


def test_continued_person_needs_most_of_the_old_faces():
    old_groups = {1: {10, 11, 12, 13}, 2: {20, 21, 22}}
    old_person_of = {f: pid for pid, fids in old_groups.items() for f in fids}

    def continued(*faces):
        return _continued_person(list(faces), old_person_of, old_groups)

    assert continued(10, 11, 12, 99) == 1
    assert continued(10, 11, 98, 99) is None  # exactly half: the other half has an equal claim
    assert continued(98, 99) is None
    assert continued(10, 11, 12, 13, 20, 21, 22) == 1  # two people joined: the larger one stays


def _identity_stage(lib, monkeypatch):
    """Run the stage; return how often faces were actually clustered."""
    runs = []

    def spy(db, **kwargs):
        runs.append(1)
        return run_graph_clustering(db, **kwargs)

    monkeypatch.setattr("autosorter.core.graph_cluster.run_graph_clustering", spy)
    summary = {}
    PipelineWorker(None, None)._run_identity_stage(lib.db, summary)
    assert summary["persons_found"] == lib.db.count_persons()
    return len(runs)


def test_scan_without_new_faces_does_not_regroup_people(lib, monkeypatch):
    faces = lib.add("A", 6)
    assert _identity_stage(lib, monkeypatch) == 1  # flag absent: library from an older version
    lib.db.unassign_face(faces[0])
    assert _identity_stage(lib, monkeypatch) == 0

    lib.add("B", 6)
    lib.db.set_meta("needs_clustering", "1")  # what the detection stage does for new faces
    assert _identity_stage(lib, monkeypatch) == 1
    assert _identity_stage(lib, monkeypatch) == 0
    assert lib.person_of(faces[0]) is None
