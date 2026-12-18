"""Regression tests: re-running graph clustering must never undo user work."""
from pathlib import Path

import numpy as np
import pytest

from autosorter.core.db import Database
from autosorter.core.graph_cluster import run_graph_clustering


class Lib:
    """Tiny synthetic library: tight identities in 128-d, one image per face."""

    def __init__(self, tmp_path: Path):
        self.db = Database(tmp_path / "t.db")
        self.rng = np.random.default_rng(1)
        self.base = {k: self.rng.normal(size=128) for k in "ABC"}
        self.n = 0

    def add(self, who: str, image_id: int | None = None) -> int:
        v = self.base[who] + self.rng.normal(0, 0.02, 128)
        v = (v / np.linalg.norm(v)).astype(np.float32)
        if image_id is None:
            self.n += 1
            image_id = self.db.upsert_image(f"/img{self.n}.jpg", 1, 1.0, status="processed")
        fid = self.db.insert_face(image_id, 0, 0, 50, 50, 0.99, quality=0.9)
        self.db.update_embedding(fid, v.tobytes())
        return fid

    def person_of(self, face_id: int):
        return self.db.get_face_by_id(face_id)["person_id"]


@pytest.fixture
def lib(tmp_path: Path):
    lb = Lib(tmp_path)
    lb.a = [lb.add("A") for _ in range(8)]
    lb.b = [lb.add("B") for _ in range(8)]
    run_graph_clustering(lb.db)
    yield lb
    lb.db.close()


def test_rename_survives_rerun_and_new_photo_is_filed(lib):
    mom = lib.person_of(lib.a[0])
    lib.db.rename_person(mom, "Mom")
    new_face = lib.add("A")
    run_graph_clustering(lib.db)
    assert lib.db.get_person_by_id(mom)["display_name"] == "Mom"
    assert len(lib.db.get_faces_for_person(mom)) == 9
    assert lib.person_of(new_face) == mom
    assert lib.db.get_person_by_id(mom)["face_count"] == 9
    assert lib.db.count_persons() == 2  # no duplicate of Mom


def test_user_moved_face_stays_put(lib):
    target = lib.person_of(lib.b[0])
    lib.db.reassign_face(lib.a[1], target)
    run_graph_clustering(lib.db)
    row = lib.db.get_face_by_id(lib.a[1])
    assert row["person_id"] == target and row["assign_source"] == "user"


def test_not_this_person_stays_unassigned(lib):
    lib.db.unassign_face(lib.a[2])
    run_graph_clustering(lib.db)
    assert lib.person_of(lib.a[2]) is None


def test_stranger_is_not_attached_to_named_person(lib):
    mom = lib.person_of(lib.a[0])
    lib.db.rename_person(mom, "Mom")
    stranger = lib.add("C")
    run_graph_clustering(lib.db)
    assert lib.person_of(stranger) != mom


def test_same_person_never_twice_in_one_photo(lib):
    mom = lib.person_of(lib.a[0])
    lib.db.rename_person(mom, "Mom")
    img = lib.db.upsert_image("/pair.jpg", 1, 1.0, status="processed")
    lib.add("A", img)
    lib.add("A", img)
    run_graph_clustering(lib.db)
    dup = lib.db._conn.execute(
        "SELECT 1 FROM faces WHERE person_id IS NOT NULL "
        "GROUP BY person_id, image_id HAVING COUNT(*) > 1"
    ).fetchall()
    assert dup == []


def test_failure_during_write_rolls_back(lib, monkeypatch):
    for _ in range(6):
        lib.add("C")  # a new unprotected cluster forces insert_person
    before = (
        lib.db._conn.execute("SELECT COUNT(*) FROM persons").fetchone()[0],
        lib.db._conn.execute("SELECT COUNT(*) FROM faces WHERE person_id IS NOT NULL").fetchone()[0],
    )

    def boom(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(lib.db, "insert_person", boom)
    with pytest.raises(RuntimeError):
        run_graph_clustering(lib.db)
    after = (
        lib.db._conn.execute("SELECT COUNT(*) FROM persons").fetchone()[0],
        lib.db._conn.execute("SELECT COUNT(*) FROM faces WHERE person_id IS NOT NULL").fetchone()[0],
    )
    assert before == after


def test_person_numbers_never_collide(tmp_path: Path):
    db = Database(tmp_path / "t.db")
    ids = [db.insert_person(f"Person {db.get_next_person_number()}", b"x") for _ in range(3)]
    db.delete_person(ids[0])
    new = db.insert_person(f"Person {db.get_next_person_number()}", b"x")
    names = [r["display_name"] for r in db.get_all_persons()]
    assert len(names) == len(set(names))
    assert db.get_person_by_id(new) is not None
    db.close()


def test_rerun_without_any_user_work_does_not_duplicate_people(lib):
    """Regression: with no protected persons, old auto persons must be replaced, not kept."""
    assert lib.db.count_persons() == 2
    for _ in range(3):
        run_graph_clustering(lib.db)
    assert lib.db.count_persons() == 2


def test_person_created_with_a_name_is_user_set_and_survives_recluster(lib):
    """create_person_for_face(name) must mark the name user-set so clustering protects it."""
    face = lib.add("C")
    pid = lib.db.create_person_for_face(face, "  Rohan ")

    row = lib.db.get_person_by_id(pid)
    assert row["display_name"] == "Rohan"
    assert row["name_is_user_set"] == 1

    run_graph_clustering(lib.db)

    row = lib.db.get_person_by_id(pid)
    assert row is not None and row["display_name"] == "Rohan"
    face_row = lib.db.get_face_by_id(face)
    assert face_row["person_id"] == pid and face_row["assign_source"] == "user"


def test_person_created_without_a_name_is_not_user_set(lib):
    face = lib.add("C")
    pid = lib.db.create_person_for_face(face)  # auto name
    row = lib.db.get_person_by_id(pid)
    assert row["display_name"].startswith("Person ")
    assert row["name_is_user_set"] == 0


def test_two_new_clusters_sharing_photos_do_not_both_join_one_protected_person(lib):
    """Co-occurrence firewall for protected persons.

    Two new, mutually dissimilar clusters X and Y are each similar enough to the named
    person (cos ~0.6) to be attached to her, and they share photos (every photo contains
    one X face and one Y face). Only one of them may join her; the other would put two
    faces from the same photo into one person.
    """
    rng = np.random.default_rng(7)
    a = lib.base["A"] / np.linalg.norm(lib.base["A"])
    o1 = rng.normal(size=128)
    o1 -= (o1 @ a) * a
    o1 /= np.linalg.norm(o1)
    o2 = rng.normal(size=128)
    o2 -= (o2 @ a) * a + (o2 @ o1) * o1
    o2 /= np.linalg.norm(o2)
    # Scale so the lib's small per-face noise stays small relative to the vector.
    lib.base["X"] = 10 * (0.6 * a + 0.8 * o1)
    lib.base["Y"] = 10 * (0.6 * a + 0.8 * o2)  # cos(X, Y) = 0.36, below the graph threshold

    mom = lib.person_of(lib.a[0])
    lib.db.rename_person(mom, "Mom")

    shared_faces = []
    for i in range(6):
        img = lib.db.upsert_image(f"/shared{i}.jpg", 1, 1.0, status="processed")
        shared_faces.append((lib.add("X", img), lib.add("Y", img)))

    run_graph_clustering(lib.db)

    dup = lib.db._conn.execute(
        "SELECT image_id FROM faces WHERE person_id IS NOT NULL "
        "GROUP BY person_id, image_id HAVING COUNT(*) > 1"
    ).fetchall()
    assert dup == [], "two faces from one photo ended up in the same person"
    assert lib.db.get_person_by_id(mom)["display_name"] == "Mom"
    # Exactly one of the two look-alike clusters joined Mom; the other became its own person.
    joined = sum(1 for fx, fy in shared_faces for f in (fx, fy) if lib.person_of(f) == mom)
    assert joined == 6


def test_deleted_person_faces_do_not_recluster_on_rescan(tmp_path: Path):
    """Regression: deleting a person must lock its faces as user-unassigned so Re-scan never recreates it."""
    from autosorter.app.people_panel import recheck_unassigned_faces

    data_dir = tmp_path / ".autosorter"
    data_dir.mkdir(parents=True)
    lb = Lib(data_dir)
    # Lib writes t.db; also test against library.db for recheck_unassigned_faces
    lb.db.close()

    db_path = data_dir / "library.db"
    db = Database(db_path)
    rng = np.random.default_rng(11)
    base_a = rng.normal(size=128)
    base_b = rng.normal(size=128)

    a_faces = []
    b_faces = []
    for i in range(6):
        va = (base_a + rng.normal(0, 0.02, 128)).astype(np.float32)
        va /= np.linalg.norm(va)
        iid_a = db.upsert_image(f"/a_{i}.jpg", 1, 1.0, status="processed")
        fid_a = db.insert_face(iid_a, 0, 0, 50, 50, 0.99, quality=0.9)
        db.update_embedding(fid_a, va.tobytes())
        a_faces.append(fid_a)

        vb = (base_b + rng.normal(0, 0.02, 128)).astype(np.float32)
        vb /= np.linalg.norm(vb)
        iid_b = db.upsert_image(f"/b_{i}.jpg", 1, 1.0, status="processed")
        fid_b = db.insert_face(iid_b, 0, 0, 50, 50, 0.99, quality=0.9)
        db.update_embedding(fid_b, vb.tobytes())
        b_faces.append(fid_b)

    run_graph_clustering(db)
    assert db.count_persons() == 2

    unwanted_pid = db.get_face_by_id(a_faces[0])["person_id"]
    kept_pid = db.get_face_by_id(b_faces[0])["person_id"]
    assert unwanted_pid is not None and kept_pid is not None

    # User deletes the unwanted person card
    db.delete_person(unwanted_pid)
    for fid in a_faces:
        row = db.get_face_by_id(fid)
        assert row["person_id"] is None
        assert row["assign_source"] == "user"

    # Subsequent Re-scan / graph clustering must NOT recreate the deleted person
    run_graph_clustering(db)
    assert db.count_persons() == 1
    for fid in a_faces:
        assert db.get_face_by_id(fid)["person_id"] is None
    db.close()

    # Even if another person has a similar centroid, Recheck in Unassigned Faces must skip user-unassigned faces
    moved = recheck_unassigned_faces(data_dir, min_sim=-1.0, strong_sim=-1.0, min_top_k=-1.0)
    assert moved == {}
