"""Merging people must not lose a typed name, and Undo must restore exactly what was there."""
import pytest

from autosorter.app.people_panel import _merge_with_undo
from autosorter.core.db import Database


@pytest.fixture
def db(tmp_path):
    with Database(tmp_path / "library.db") as database:
        yield database


def _person(db, name, qualities, named=False):
    pid = db.insert_person(name, None, name_is_user_set=int(named))
    faces = []
    for quality in qualities:
        image_id = db.upsert_image(f"/{name}{len(faces)}.jpg", 1, 1.0, status="processed")
        face_id = db.insert_face(image_id, 0, 0, 9, 9, 0.9, quality=quality)
        faces.append(face_id)
    db.assign_faces_auto(faces, pid, 0.7)
    db.recompute_person_centroid(pid)
    return pid, faces


def _snapshot(db):
    persons = [tuple(r) for r in db._conn.execute("SELECT * FROM persons ORDER BY id")]
    faces = db._conn.execute(
        "SELECT id, person_id, assign_source, assign_conf FROM faces ORDER BY id"
    )
    return persons, [tuple(r) for r in faces]


@pytest.mark.parametrize("src_named, dst_named, expected", [
    (True, False, "Mum"), (False, True, "Person 2"), (True, True, "Person 2"),
])
def test_typed_name_is_kept_and_undo_restores_everything(db, src_named, dst_named, expected):
    src, src_faces = _person(db, "Mum", [0.9, 0.5], src_named)
    dst, dst_faces = _person(db, "Person 2", [0.6], dst_named)
    db.update_person_cover(src, src_faces[1], user_set=True)
    before = _snapshot(db)

    merge = db.merge_persons(src, dst)
    assert db.get_person_by_id(src) is None
    assert db.get_person_by_id(dst)["display_name"] == expected
    assert db.get_person_by_id(dst)["name_is_user_set"] == 1
    assert {f["id"] for f in db.get_faces_for_person(dst)} == {*src_faces, *dst_faces}

    db.undo_merge(merge)
    assert _snapshot(db) == before


def test_undo_leaves_later_changes_alone(db):
    src, src_faces = _person(db, "Mum", [0.9, 0.5], named=True)
    dst, _ = _person(db, "Person 2", [0.6])
    other, _ = _person(db, "Person 3", [0.6])
    merge = db.merge_persons(src, dst)
    db.reassign_face(src_faces[0], other)
    db.rename_person(dst, "Grandma")

    db.undo_merge(merge)
    assert db.get_face_by_id(src_faces[0])["person_id"] == other
    assert db.get_face_by_id(src_faces[1])["person_id"] == src
    assert db.get_person_by_id(dst)["display_name"] == "Grandma"


def test_merging_into_self_or_a_person_that_is_gone_changes_nothing(db):
    src, _ = _person(db, "Mum", [0.9], named=True)
    before = _snapshot(db)
    assert db.merge_persons(src, src) is None
    assert db.merge_persons(src, 999) is None
    assert _snapshot(db) == before


def test_message_names_the_person_that_remains(db, tmp_path):
    src, _ = _person(db, "Mum", [0.9], named=True)
    dst, _ = _person(db, "Person 2", [0.6])
    src_name, dst_name, undo = _merge_with_undo(tmp_path, src, dst)
    assert (src_name, dst_name) == ("Unnamed 1", "Mum")  # unnamed people are shown like this
    undo()
    assert db.get_person_by_id(src)["display_name"] == "Mum"
    assert db.get_person_by_id(dst)["display_name"] == "Person 2"
