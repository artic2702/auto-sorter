"""
Upkeep of people after clustering: cover photos, and re-checking who a face belongs to.

Grouping faces into people is done in graph_cluster.py.
"""

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np

from autosorter.core.db import Database
from autosorter.core.face_embed import FaceRecognizer


def pick_cover_faces(db: Database) -> None:
    """
    For each person, set the cover face to the highest-quality face (or keep the user's pick).

    Called after clustering is complete. The cover face is the thumbnail
    displayed on the person card in the People panel.
    """
    for person in db.get_all_persons():
        faces = db.get_faces_for_person(person["id"])
        if faces:
            db.refresh_person_cover(person, faces)


def clean_up_person_album(
    db: Database,
    person_id: int,
    min_sim: float = 0.46,
    min_margin: float = 0.03,
) -> Dict[str, int]:
    """
    Re-check all auto-assigned faces in a person's album against all other persons.

    Semi-Supervised Active Learning Rationale:
    When a user manually shifts a misfiled photo out of Person A into Person B,
    Person B's centroid immediately adapts to represent that new angle or pose.
    This function sweeps through Person A's remaining photos and asks:
    'Are there any other photos here that are now mathematically closer to Person B
    than to Person A, and free of photo collisions?'
    If so, it shifts them automatically, saving the user from manually moving 10 photos one by one.

    Safety & Production Invariants:
    1. Permanent User Locks: Any face with assign_source == 'user' is strictly skipped.
    2. Co-Occurrence Firewall: A face is never moved to a target person if that target
       person already appears in that photograph.
    3. Dual Gating: Requires both high absolute confidence (sim >= min_sim) AND relative
       superiority over the current person (sim - current_sim >= min_margin).
    4. Atomic Consistency: Centroids and photo counts of all affected persons are
       recomputed within a single SQLite transaction.

    Returns:
        Dict[str, int]: Mapping of target person display_name -> count of faces shifted.
    """
    # Fetch all faces currently allotted to this person
    faces = db.get_faces_for_person(person_id)
    if not faces:
        return {}

    # Fetch current person record and its centroid
    current_person = db.get_person_by_id(person_id)
    if not current_person or not current_person["centroid"]:
        return {}

    # Convert stored centroid bytes into an active 128-D unit vector
    c_current = FaceRecognizer.bytes_to_embedding(current_person["centroid"])

    # Fetch all other candidate persons in the database who have valid centroids
    all_other_persons = [p for p in db.get_all_persons() if p["id"] != person_id and p["centroid"]]
    if not all_other_persons:
        return {}

    # Pre-cache other person centroids and their existing image ID footprints for O(1) checks
    other_centroids: Dict[int, np.ndarray] = {}
    other_images: Dict[int, Set[int]] = {}
    person_names: Dict[int, str] = {}

    for p in all_other_persons:
        pid = p["id"]
        other_centroids[pid] = FaceRecognizer.bytes_to_embedding(p["centroid"])
        # Co-occurrence index: track all photo IDs where this candidate person already has a face
        other_images[pid] = {f["image_id"] for f in db.get_faces_for_person(pid)}
        person_names[pid] = p["display_name"]

    # Keep track of moved photos for user-facing summary report
    moved_counts: Dict[str, int] = defaultdict(int)
    # Track all person IDs that gained or lost faces so their centroids can be recomputed
    affected_pids: Set[int] = {person_id}

    # Execute all updates within an atomic database transaction
    with db.transaction():
        for f in faces:
            # Rule 1: Never alter user-confirmed face assignments
            if f["assign_source"] == "user" or not f["embedding"]:
                continue

            # Load the face's 128-D embedding vector
            emb = FaceRecognizer.bytes_to_embedding(f["embedding"])

            # Compute current cosine similarity to the person it is currently sitting in
            s_current = float(emb @ c_current)

            best_pid = None
            best_sim = -1.0

            # Test similarity against every other candidate person in the library
            for pid, c_other in other_centroids.items():
                # Rule 2: Defense-in-depth Firewall. Two faces in the same photo cannot link!
                if f["image_id"] in other_images[pid]:
                    continue

                # Cosine similarity dot product
                sim = float(emb @ c_other)
                if sim > best_sim:
                    best_sim = sim
                    best_pid = pid

            # Rule 3: Dual-gating check.
            # Must meet minimum absolute similarity (0.46) AND beat current person by margin (0.03)
            if best_pid is not None and best_sim >= min_sim and (best_sim - s_current) >= min_margin:
                # Reassign face in SQLite to the better-matching person
                db.assign_face_to_person(f["id"], best_pid, source="auto", confidence=best_sim)
                # Update in-memory image footprint so subsequent faces from the same photo cannot follow
                other_images[best_pid].add(f["image_id"])
                # Record the shift for the summary dialog
                moved_counts[person_names[best_pid]] += 1
                affected_pids.add(best_pid)

        # Recompute mathematical centroids and face counts for every person that was modified
        for pid in affected_pids:
            p_faces = db.get_faces_for_person(pid)
            if not p_faces:
                # If an auto-created person lost all its faces and is now empty, delete it
                p = db.get_person_by_id(pid)
                if p and p["name_is_user_set"] == 0:
                    db.delete_person(pid)
                continue

            # Re-average all remaining valid face embeddings
            valid_embs = [FaceRecognizer.bytes_to_embedding(f["embedding"]) for f in p_faces if f["embedding"]]
            if valid_embs:
                new_c = np.mean(valid_embs, axis=0)
                norm = np.linalg.norm(new_c)
                new_c /= (norm if norm > 1e-9 else 1.0)
                new_c_bytes = FaceRecognizer.embedding_to_bytes(new_c)
                db.update_person_centroid(pid, new_c_bytes, face_count=len(p_faces))

        # Re-pick highest quality cover faces for all cards
        pick_cover_faces(db)

    return dict(moved_counts)


def recheck_unassigned_faces(
    data_folder: Path,
    min_sim: float = 0.48,
    strong_sim: float = 0.55,
    top_k: int = 5,
    min_top_k: float = 0.44,
    min_margin: float = 0.02,
) -> Dict[int, int]:
    """
    Match unassigned faces against existing people using centroid & top-K checks.

    Returns {person id: number of faces that were added}.
    """
    with Database(data_folder / "library.db") as db:
        unknown_faces = db.get_unknown_faces()
        persons = [p for p in db.get_all_persons() if p["centroid"]]
        if not unknown_faces or not persons:
            return {}

        person_ids = [int(p["id"]) for p in persons]
        centroids = np.stack([FaceRecognizer.bytes_to_embedding(p["centroid"]) for p in persons])
        person_members: Dict[int, Any] = {}  # person id -> one embedding per row
        people_in_image: Dict[int, List[int]] = defaultdict(list)  # image id -> rows in centroids

        for row, pid in enumerate(person_ids):
            p_faces = db.get_faces_for_person(pid)
            members = [
                FaceRecognizer.bytes_to_embedding(f["embedding"])
                for f in p_faces
                if f["embedding"] is not None
            ]
            person_members[pid] = np.stack(members) if members else centroids[row:row + 1]
            for f in p_faces:
                people_in_image[int(f["image_id"])].append(row)

        matches: List[tuple[int, int, float]] = []  # (face id, person id, similarity)
        for face in unknown_faces:
            if not face["embedding"] or face["assign_source"] == "user":
                continue
            emb = FaceRecognizer.bytes_to_embedding(face["embedding"])
            img_id = int(face["image_id"])

            sims = centroids @ emb
            sims[people_in_image[img_id]] = -np.inf  # nobody is in the same photo twice
            best = int(np.argmax(sims))
            best_sim, best_pid = float(sims[best]), person_ids[best]
            if best_sim < min(min_sim, strong_sim):
                continue  # also when everybody is already in this photo
            sims[best] = -np.inf
            second_sim = max(float(sims.max()), -1.0)

            member_sims = person_members[best_pid] @ emb
            top_avg = float(np.sort(member_sims)[-top_k:].mean())

            is_strong = best_sim >= strong_sim and top_avg >= min_top_k
            is_good = (
                best_sim >= min_sim
                and top_avg >= min_top_k
                and (best_sim - second_sim) >= min_margin
            )
            if not (is_strong or is_good):
                continue

            matches.append((int(face["id"]), best_pid, best_sim))
            people_in_image[img_id].append(best)
            person_members[best_pid] = np.vstack([person_members[best_pid], emb])

        # Matching can take a while and the user may be editing meanwhile, so the library is only
        # locked now, and matches that no longer apply are dropped.
        moved_counts: Dict[int, int] = defaultdict(int)
        with db.transaction(immediate=True):
            for face_id, pid, similarity in matches:
                if db.assign_if_still_unassigned(face_id, pid, similarity):
                    moved_counts[pid] += 1
            for pid in moved_counts:
                db.recompute_person_centroid(pid)
            if moved_counts:
                pick_cover_faces(db)

    return dict(moved_counts)
