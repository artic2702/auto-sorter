"""
The user's own edits to faces: moving them to a person, unassigning them, and deleting them.

Each edit is saved together with the changes it causes to the people involved, or not at all.
"""

import logging
from pathlib import Path
from typing import List, Optional, Sequence

from autosorter.core.db import Database

log = logging.getLogger(__name__)


def _unique(face_ids: Sequence[int]) -> List[int]:
    return list(dict.fromkeys(int(fid) for fid in face_ids if fid is not None))


def bulk_reassign_faces(
    data_folder: Path,
    face_ids: Sequence[int],
    target_person_id: Optional[int],
    new_person_name: Optional[str] = None,
) -> tuple[int, str]:
    """
    Move faces to an existing person, or to a new one (target -1 and a name).

    Returns (number of faces, name of the person), or (0, "") if there is nothing to do.
    """
    unique_ids = _unique(face_ids)
    new_name = (new_person_name or "").strip()
    to_new_person = target_person_id == -1 and bool(new_name)
    if not unique_ids or not (to_new_person or (target_person_id or 0) > 0):
        return 0, ""

    with Database(data_folder / "library.db") as db, db.transaction(immediate=True):
        affected = db.get_person_ids_of_faces(unique_ids)
        if to_new_person:
            person_id = db.create_person_for_face(unique_ids[0], new_name)
        else:
            person_id = int(target_person_id)
        db.set_person_of_faces(unique_ids, person_id)
        for pid in affected | {person_id}:
            db.recompute_person_centroid(pid)
        person = db.get_person_by_id(person_id)
        return len(unique_ids), person["display_name"] if person else "Person"


def bulk_unassign_faces(data_folder: Path, face_ids: Sequence[int]) -> int:
    """Move faces out of their person, back to Unassigned Faces."""
    unique_ids = _unique(face_ids)
    if not unique_ids:
        return 0
    with Database(data_folder / "library.db") as db, db.transaction(immediate=True):
        affected = db.get_person_ids_of_faces(unique_ids)
        db.set_person_of_faces(unique_ids, None)
        for pid in affected:
            db.recompute_person_centroid(pid)
    return len(unique_ids)


def bulk_delete_faces(data_folder: Path, face_ids: Sequence[int]) -> int:
    """Permanently delete face detections. Later scans will not detect them again."""
    face_thumbs_root = (data_folder / "face_thumbs").resolve()
    with Database(data_folder / "library.db") as db:
        with db.transaction(immediate=True):
            faces = [f for f in map(db.get_face_by_id, _unique(face_ids)) if f]
            db.delete_faces([f["id"] for f in faces])
            for pid in {f["person_id"] for f in faces} - {None}:
                db.recompute_person_centroid(pid)

        for thumb_path in {f["thumb_path"] for f in faces} - {None, ""}:
            try:
                thumb = Path(thumb_path).resolve()
                if face_thumbs_root in thumb.parents and not db.is_face_thumb_used(thumb_path):
                    thumb.unlink(missing_ok=True)
            except OSError:
                log.warning("Could not delete face thumbnail %s", thumb_path, exc_info=True)
    return len(faces)
