"""Matching unassigned faces runs in the background, so edits made meanwhile must win."""
import numpy as np
import pytest

from autosorter.app import people_panel
from autosorter.core.db import Database


def _embedding(base, noise=0.02, seed=0):
    v = base + np.random.default_rng(seed).normal(0, noise, 128)
    return (v / np.linalg.norm(v)).astype(np.float32).tobytes()


@pytest.fixture
def library(tmp_path):
    """Two people, and five unassigned faces of the first one in photos of their own."""
    rng = np.random.default_rng(5)
    bases = [rng.normal(size=128) for _ in range(2)]
    with Database(tmp_path / "library.db") as db:
        def face(name, base, seed, person=None):
            image_id = db.upsert_image(f"/{name}.jpg", 1, 1.0, status="processed")
            face_id = db.insert_face(image_id, 0, 0, 9, 9, 0.9, quality=0.5)
            db.update_embedding(face_id, _embedding(base, seed=seed))
            if person:
                db.assign_face_to_person(face_id, person)
            return face_id

        people = [db.insert_person(n, None, name_is_user_set=1) for n in ("Mum", "Bob")]
        for p, base in zip(people, bases):
            for k in range(4):
                face(f"{p}_{k}", base, k, p)
            db.recompute_person_centroid(p)
        unknown = [face(f"u{k}", bases[0], 50 + k) for k in range(5)]
    return tmp_path, people, unknown


def _owners(folder, faces):
    with Database(folder / "library.db") as db:
        return [f and f["person_id"] for f in (db.get_face_by_id(i) for i in faces)]


def test_faces_are_matched(library):
    folder, (mum, _bob), unknown = library
    assert people_panel.recheck_unassigned_faces(folder) == {"Mum": 5}
    assert _owners(folder, unknown) == [mum] * 5
    with Database(folder / "library.db") as db:
        assert db.get_person_by_id(mum)["face_count"] == 9


def _edit_before_saving(monkeypatch, folder, edit):
    """Run edit(db) from another connection after matching, just before the result is saved."""
    real = Database.transaction

    def transaction(self, immediate=False):
        if immediate:
            monkeypatch.setattr(Database, "transaction", real)
            with Database(folder / "library.db") as ui:
                edit(ui)
        return real(self, immediate)

    monkeypatch.setattr(Database, "transaction", transaction)


def test_edits_made_meanwhile_win(library, monkeypatch):
    folder, (mum, bob), unknown = library

    def edit(db):
        db.reassign_face(unknown[0], bob)
        db.reassign_face(unknown[1], mum)
        db.unassign_face(unknown[1])  # "not this person"
        db._conn.execute("DELETE FROM faces WHERE id = ?", (unknown[2],))
        same_photo = db.get_face_by_id(unknown[3])["image_id"]
        db.assign_face_to_person(db.insert_face(same_photo, 5, 5, 9, 9, 0.9), mum)

    _edit_before_saving(monkeypatch, folder, edit)
    assert people_panel.recheck_unassigned_faces(folder) == {"Mum": 1}
    assert _owners(folder, unknown) == [bob, None, None, None, mum]


def test_person_deleted_meanwhile(library, monkeypatch):
    folder, (mum, _bob), unknown = library
    _edit_before_saving(monkeypatch, folder, lambda db: db.delete_person(mum))
    assert people_panel.recheck_unassigned_faces(folder) == {}
    assert _owners(folder, unknown) == [None] * 5
