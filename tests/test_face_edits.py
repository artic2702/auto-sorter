"""An edit of several faces is saved completely, together with the people it affects, or not at all."""
import pytest

from autosorter.core.db import Database
from autosorter.core.face_edits import bulk_delete_faces, bulk_reassign_faces, bulk_unassign_faces


@pytest.fixture
def library(tmp_path):
    """Mum (faces 0-2) and Bob (faces 3-4), each face in a photo of its own."""
    thumbs = tmp_path / "face_thumbs"
    thumbs.mkdir()
    with Database(tmp_path / "library.db") as db:
        people = [db.insert_person(n, None, name_is_user_set=1) for n in ("Mum", "Bob")]
        faces = []
        for k in range(5):
            (thumbs / f"{k}.jpg").write_bytes(b"x")
            image_id = db.upsert_image(f"/{k}.jpg", 1, 1.0, status="processed")
            faces.append(
                db.insert_face(image_id, 0, 0, 9, 9, 0.9, quality=0.5, thumb_path=str(thumbs / f"{k}.jpg"))
            )
            db.assign_face_to_person(faces[k], people[k > 2])
        for p in people:
            db.recompute_person_centroid(p)
    return tmp_path, people, faces


def _state(folder):
    with Database(folder / "library.db") as db:
        counts = {p["display_name"]: p["face_count"] for p in db.get_all_persons()}
        return counts, db.get_face_person_map()


def test_reassign_to_existing_and_new_person(library):
    folder, (mum, bob), faces = library
    assert bulk_reassign_faces(folder, [faces[0], faces[0], faces[1]], bob) == (2, "Bob")
    assert _state(folder)[0] == {"Mum": 1, "Bob": 4}
    assert bulk_reassign_faces(folder, [faces[1], faces[2]], -1, " Eve ") == (2, "Eve")
    assert _state(folder)[0] == {"Mum": 0, "Bob": 3, "Eve": 2}  # named people are never dropped
    assert bulk_reassign_faces(folder, [], bob) == (0, "")
    assert bulk_reassign_faces(folder, faces, -1, " ") == (0, "")
    assert bulk_reassign_faces(folder, faces, None) == (0, "")


def test_unassign_and_delete(library):
    folder, (mum, bob), faces = library
    assert bulk_unassign_faces(folder, faces[:2]) == 2
    counts, owners = _state(folder)
    assert counts == {"Mum": 1, "Bob": 2}
    assert [owners[f] for f in faces] == [None, None, mum, bob, bob]

    assert bulk_delete_faces(folder, [faces[3], 999]) == 1
    counts, owners = _state(folder)
    assert counts == {"Mum": 1, "Bob": 1} and faces[3] not in owners
    left = {p.name for p in (folder / "face_thumbs").iterdir()}
    assert left == {"0.jpg", "1.jpg", "2.jpg", "4.jpg"}
    with Database(folder / "library.db") as db:
        assert db.count_images_needing_detection() == 0  # the photo is not searched again


@pytest.mark.parametrize("edit", [
    lambda folder, bob, faces: bulk_reassign_faces(folder, faces[:2], bob),
    lambda folder, bob, faces: bulk_reassign_faces(folder, faces[:2], -1, "Eve"),
    lambda folder, bob, faces: bulk_unassign_faces(folder, faces[:2]),
    lambda folder, bob, faces: bulk_delete_faces(folder, faces[:2]),
])
def test_interrupted_edit_changes_nothing(library, monkeypatch, edit):
    folder, (_mum, bob), faces = library
    before = _state(folder)

    def crash(*args):
        raise RuntimeError("stopped halfway")

    monkeypatch.setattr(Database, "recompute_person_centroid", crash)
    with pytest.raises(RuntimeError):
        edit(folder, bob, faces)
    assert _state(folder) == before
    assert len(list((folder / "face_thumbs").iterdir())) == 5
