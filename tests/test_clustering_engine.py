"""Tests of the people table: creating, renaming and counting people, and their cover faces."""

from pathlib import Path

import numpy as np

from autosorter.core.db import Database
from autosorter.core.face_embed import FaceRecognizer


# ──────────────────────────────────────────────────────────
# Helper: create a normalized embedding from a seed
# ──────────────────────────────────────────────────────────

def _make_embedding(seed: int = 42) -> np.ndarray:
    """Create a deterministic L2-normalized 128-dim embedding."""
    rng = np.random.default_rng(seed=seed)
    emb = rng.standard_normal(128).astype(np.float32)
    emb = emb / np.linalg.norm(emb)
    return emb


def _emb_bytes(seed: int = 42) -> bytes:
    """Create an embedding and convert to bytes for DB storage."""
    return FaceRecognizer.embedding_to_bytes(_make_embedding(seed))


def _insert_face_with_embedding(
    db: Database,
    image_id: int,
    quality: float = 0.7,
    seed: int = 42,
) -> int:
    """Insert a face with a valid embedding, return face_id."""
    face_id = db.insert_face(
        image_id, 10, 10, 80, 100, 0.9,
        quality=quality,
        thumb_path=f"/tmp/face_{seed}.jpg",
    )
    emb = _make_embedding(seed)
    db.update_embedding(face_id, FaceRecognizer.embedding_to_bytes(emb))
    return face_id


# ──────────────────────────────────────────────────────────
# Database: persons table tests
# ──────────────────────────────────────────────────────────

class TestPersonsTable:
    """Tests for the persons table schema and basic CRUD."""

    def test_persons_table_exists(self, tmp_path: Path):
        """Schema creates the persons table."""
        db = Database(tmp_path / "test.db")
        # Should not raise — table exists
        cursor = db._conn.execute(
            "SELECT COUNT(*) FROM persons"
        )
        assert cursor.fetchone()[0] == 0
        db.close()

    def test_insert_person(self, tmp_path: Path):
        """Can create a person with a centroid."""
        db = Database(tmp_path / "test.db")
        centroid = _emb_bytes(42)
        pid = db.insert_person("Person 1", centroid, face_count=1)
        assert pid > 0

        person = db.get_person_by_id(pid)
        assert person is not None
        assert person["display_name"] == "Person 1"
        assert person["face_count"] == 1
        assert person["name_is_user_set"] == 0
        assert person["hidden"] == 0
        assert person["merged_into"] is None
        db.close()

    def test_rename_person(self, tmp_path: Path):
        """Rename sets name and marks name_is_user_set=1."""
        db = Database(tmp_path / "test.db")
        pid = db.insert_person("Person 1", _emb_bytes(), face_count=1)

        db.rename_person(pid, "Alex")

        person = db.get_person_by_id(pid)
        assert person["display_name"] == "Alex"
        assert person["name_is_user_set"] == 1
        db.close()

    def test_rename_survives_restart(self, tmp_path: Path):
        """Rename persists after closing and reopening the database."""
        db_path = tmp_path / "test.db"

        # Create and rename
        db = Database(db_path)
        pid = db.insert_person("Person 1", _emb_bytes(), face_count=1)
        db.rename_person(pid, "Mom")
        db.close()

        # Reopen and verify
        db2 = Database(db_path)
        person = db2.get_person_by_id(pid)
        assert person["display_name"] == "Mom"
        assert person["name_is_user_set"] == 1
        db2.close()

    def test_assign_face_to_person(self, tmp_path: Path):
        """assign_face_to_person sets person_id on the face row."""
        db = Database(tmp_path / "test.db")
        img_id = db.upsert_image("photo.jpg", 100, 1.0, status="processed")
        face_id = db.insert_face(img_id, 10, 10, 80, 100, 0.9)
        pid = db.insert_person("Person 1", _emb_bytes(), face_count=1)

        db.assign_face_to_person(face_id, pid, source="auto", confidence=0.65)

        face = db.get_face_by_id(face_id)
        assert face["person_id"] == pid
        assert face["assign_source"] == "auto"
        assert abs(face["assign_conf"] - 0.65) < 0.001
        db.close()

    def test_get_all_persons_ordered(self, tmp_path: Path):
        """get_all_persons returns persons ordered by face_count DESC."""
        db = Database(tmp_path / "test.db")
        p1 = db.insert_person("A", _emb_bytes(1), face_count=10)
        p2 = db.insert_person("B", _emb_bytes(2), face_count=50)
        p3 = db.insert_person("C", _emb_bytes(3), face_count=25)

        persons = db.get_all_persons()
        assert len(persons) == 3
        assert persons[0]["id"] == p2  # 50 faces, most
        assert persons[1]["id"] == p3  # 25 faces
        assert persons[2]["id"] == p1  # 10 faces, least
        db.close()

    def test_get_faces_for_person(self, tmp_path: Path):
        """Returns only faces assigned to that person."""
        db = Database(tmp_path / "test.db")
        img_id = db.upsert_image("photo.jpg", 100, 1.0, status="processed")

        f1 = db.insert_face(img_id, 10, 10, 80, 100, 0.9, quality=0.8)
        _f2 = db.insert_face(img_id, 200, 10, 80, 100, 0.85, quality=0.6)
        f3 = db.insert_face(img_id, 400, 10, 80, 100, 0.88, quality=0.7)

        pid = db.insert_person("Person 1", _emb_bytes(), face_count=2)
        db.assign_face_to_person(f1, pid, "auto", 0.5)
        db.assign_face_to_person(f3, pid, "auto", 0.6)

        faces = db.get_faces_for_person(pid)
        assert len(faces) == 2
        face_ids = {f["id"] for f in faces}
        assert face_ids == {f1, f3}
        db.close()

    def test_count_unassigned_faces(self, tmp_path: Path):
        """Counts faces with embeddings but no person_id."""
        db = Database(tmp_path / "test.db")
        img_id = db.upsert_image("photo.jpg", 100, 1.0, status="processed")

        # Face with embedding, no person → unassigned
        _f1 = _insert_face_with_embedding(db, img_id, seed=1)
        # Face with embedding, assigned → not counted
        f2 = _insert_face_with_embedding(db, img_id, seed=2)
        pid = db.insert_person("P", _emb_bytes(), face_count=1)
        db.assign_face_to_person(f2, pid, "auto", 0.5)

        assert db.count_unassigned_faces() == 1
        db.close()

    def test_count_persons(self, tmp_path: Path):
        """count_persons excludes hidden and merged."""
        db = Database(tmp_path / "test.db")
        db.insert_person("Visible", _emb_bytes(1), face_count=5)
        p_hidden = db.insert_person("Hidden", _emb_bytes(2), face_count=3)
        db._conn.execute("UPDATE persons SET hidden = 1 WHERE id = ?", (p_hidden,))
        db._conn.commit()

        assert db.count_persons() == 1
        db.close()

    def test_update_person_cover(self, tmp_path: Path):
        """update_person_cover sets cover_face_id."""
        db = Database(tmp_path / "test.db")
        pid = db.insert_person("P1", _emb_bytes(), face_count=1, cover_face_id=None)
        db.update_person_cover(pid, 42)

        person = db.get_person_by_id(pid)
        assert person["cover_face_id"] == 42
        db.close()


# ──────────────────────────────────────────────────────────
# Cover face tests
# ──────────────────────────────────────────────────────────

class TestCoverFace:
    """Tests for the automatic choice of the cover face."""

    def test_cover_face_is_highest_quality(self, tmp_path: Path):
        """Cover face should be the highest-quality face."""
        db = Database(tmp_path / "test.db")
        img_id = db.upsert_image("photo.jpg", 100, 1.0, status="processed")

        # Create a person
        pid = db.insert_person("Person 1", _emb_bytes(), face_count=3)

        # Add faces with different qualities
        f_low = db.insert_face(img_id, 10, 10, 40, 50, 0.8, quality=0.3,
                               thumb_path="/tmp/low.jpg")
        f_high = db.insert_face(img_id, 100, 10, 120, 150, 0.95, quality=0.9,
                                thumb_path="/tmp/high.jpg")
        f_mid = db.insert_face(img_id, 200, 10, 80, 100, 0.85, quality=0.6,
                               thumb_path="/tmp/mid.jpg")

        db.assign_face_to_person(f_low, pid, "auto", 0.5)
        db.assign_face_to_person(f_high, pid, "auto", 0.7)
        db.assign_face_to_person(f_mid, pid, "auto", 0.6)

        db.recompute_person_centroid(pid)

        person = db.get_person_by_id(pid)
        assert person["cover_face_id"] == f_high  # highest quality
        db.close()


def test_a_person_has_the_same_centroid_whoever_calculated_it(tmp_path: Path):
    """Grouping, rechecking an album and manual edits must agree, or matching would depend on
    which of them ran last."""
    from autosorter.core.cluster import clean_up_person_album
    from autosorter.core.graph_cluster import run_graph_clustering

    rng = np.random.default_rng(3)
    with Database(tmp_path / "test.db") as db:
        bases = [_make_embedding(1), _make_embedding(2)]
        for k in range(16):
            image_id = db.upsert_image(f"{k}.jpg", 100, 1.0, status="processed")
            emb = bases[k % 2] + rng.normal(0, 0.04, 128)
            face = db.insert_face(image_id, 0, 0, 9, 9, 0.9, quality=float(rng.uniform(0.2, 1)))
            db.update_embedding(
                face, FaceRecognizer.embedding_to_bytes((emb / np.linalg.norm(emb)).astype(np.float32))
            )

        def centroids():
            return {p["id"]: p["centroid"] for p in db.get_all_persons()}

        def recalculated():
            for pid in centroids():
                db.recompute_person_centroid(pid)
            return centroids()

        run_graph_clustering(db)
        grouped = centroids()
        assert len(grouped) == 2 and grouped == recalculated()

        moved, to = grouped
        db.assign_face_to_person(db.get_faces_for_person(moved)[0]["id"], to)  # misfiled
        assert clean_up_person_album(db, to)
        assert centroids() == recalculated() == grouped
