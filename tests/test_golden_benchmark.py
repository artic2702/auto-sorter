"""
Golden regression benchmark for the Sparse Constrained Graph Identity Clustering engine.

The library is generated here, from a fixed random seed, inside pytest's ``tmp_path``. Nothing
outside the temporary directory is read, written or required, so these tests run everywhere
(including CI) and can never touch a real photo library.

Synthetic library
-----------------
* 12 identities, each a random unit vector in 128-d (random pairs are nearly orthogonal).
* Two deliberately confusable identities, ``LOOKALIKE_A`` and ``LOOKALIKE_B`` (cosine 0.35).
* Each face is its identity vector plus small noise (intra-identity cosine ~0.9).
* ~30 solo photos per identity plus group photos; the first group photos contain *both*
  look-alikes together, so the co-occurrence firewall is exercised.

Properties checked
------------------
1. Accuracy: roughly one person per identity, zero co-occurrence violations, pure clusters.
2. Hard-case separation: the look-alikes never end up in the same person.
3. Order independence: shuffling the input order yields an equivalent partition.
4. User decision lock: a user-named person and a user-assigned face are never altered.
"""

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autosorter.core.db import Database
from autosorter.core.graph_cluster import (
    GraphClusterConfig,
    build_two_tier_graph,
    constrained_chinese_whispers,
    find_adaptive_knn,
    run_graph_clustering,
)

N_IDENTITIES = 12
LOOKALIKE_A, LOOKALIKE_B = 0, 1
FACES_PER_IDENTITY = 30  # solo photos per identity
NOISE_SIGMA = 0.03  # per-dimension noise -> intra-identity cosine ~0.9
LOOKALIKE_COSINE = 0.35


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def _identity_vectors(rng: np.random.Generator) -> list:
    vectors = [_unit(rng.normal(size=128)) for _ in range(N_IDENTITIES)]
    # Make identity 1 a look-alike of identity 0 at a fixed cosine.
    a = vectors[LOOKALIKE_A]
    ortho = rng.normal(size=128)
    ortho -= (ortho @ a) * a
    ortho = _unit(ortho)
    vectors[LOOKALIKE_B] = LOOKALIKE_COSINE * a + np.sqrt(1 - LOOKALIKE_COSINE**2) * ortho
    return vectors


@pytest.fixture
def golden(tmp_path: Path):
    rng = np.random.default_rng(42)
    base = _identity_vectors(rng)

    db = Database(tmp_path / "golden.db")
    face_ids, image_ids, embeddings = [], [], []
    truth = {}  # face_id -> identity index

    def add_face(identity: int, image_id: int) -> None:
        emb = _unit(base[identity] + rng.normal(0, NOISE_SIGMA, 128)).astype(np.float32)
        fid = db.insert_face(image_id, 0, 0, 60, 60, 0.99, quality=float(rng.uniform(0.6, 0.95)))
        db.update_embedding(fid, emb.tobytes())
        face_ids.append(fid)
        image_ids.append(image_id)
        embeddings.append(emb)
        truth[fid] = identity

    n_photo = 0

    def new_photo() -> int:
        nonlocal n_photo
        n_photo += 1
        return db.upsert_image(f"/synthetic/img_{n_photo:04d}.jpg", 1, 1.0, status="processed")

    with db.transaction():
        for identity in range(N_IDENTITIES):
            for _ in range(FACES_PER_IDENTITY):
                add_face(identity, new_photo())
        # Group photos: the first 8 contain both look-alikes plus one other person.
        for g in range(20):
            img = new_photo()
            if g < 8:
                members = [LOOKALIKE_A, LOOKALIKE_B, 2 + (g % (N_IDENTITIES - 2))]
            else:
                members = list(rng.choice(np.arange(2, N_IDENTITIES), size=2, replace=False))
            for identity in members:
                add_face(int(identity), img)

    data = SimpleNamespace(
        db=db,
        truth=truth,
        face_ids=np.array(face_ids, dtype=np.int32),
        image_ids=np.array(image_ids, dtype=np.int32),
        embeddings=np.stack(embeddings),
    )
    yield data
    db.close()


def _people_with_identities(data) -> dict:
    """person_id -> list of true identities of the faces now assigned to that person."""
    out = {}
    for person in data.db.get_all_persons():
        faces = data.db.get_faces_for_person(person["id"])
        out[person["id"]] = [data.truth[f["id"]] for f in faces]
    return out


def test_library_is_synthetic_and_in_the_expected_size_range(golden):
    assert 360 <= len(golden.face_ids) <= 460


def test_golden_benchmark_accuracy_and_purity(golden):
    """Clean core people, no firewall violations, pure clusters, bounded run time."""
    t0 = time.perf_counter()
    report = run_graph_clustering(golden.db, config=GraphClusterConfig(), dry_run=True)
    duration_ms = (time.perf_counter() - t0) * 1000

    assert report.passed, f"Validation failed: {report.error_message}"
    assert report.co_occurrence_violations == 0
    assert N_IDENTITIES - 2 <= report.core_people_count <= N_IDENTITIES + 2
    # Generous bound: catches pathological slowdowns without being flaky on a loaded CI box.
    assert duration_ms < 5000, f"Clustering took {duration_ms:.0f} ms"

    # Dry run must not modify the database.
    assert golden.db.count_persons() == 0

    run_graph_clustering(golden.db, config=GraphClusterConfig(), dry_run=False)
    people = _people_with_identities(golden)
    assigned = sum(len(v) for v in people.values())
    pure = sum(max(v.count(i) for i in set(v)) for v in people.values() if v)
    assert assigned >= 0.9 * len(golden.face_ids)
    assert pure / assigned >= 0.95, "clusters mix different identities"


def test_lookalike_identities_stay_separated(golden):
    """The two confusable identities must never share a person (hard-case separation)."""
    report = run_graph_clustering(golden.db, config=GraphClusterConfig(), dry_run=False)
    assert report.co_occurrence_violations == 0

    people = _people_with_identities(golden)
    for person_id, identities in people.items():
        assert not (
            LOOKALIKE_A in identities and LOOKALIKE_B in identities
        ), f"REGRESSION: look-alikes merged into person {person_id}"

    def majority_person(identity: int) -> int:
        counts = {pid: ids.count(identity) for pid, ids in people.items()}
        return max(counts, key=counts.get)

    assert majority_person(LOOKALIKE_A) != majority_person(LOOKALIKE_B)

    # No person may hold two faces from one photo.
    dup = golden.db._conn.execute(
        "SELECT 1 FROM faces WHERE person_id IS NOT NULL "
        "GROUP BY person_id, image_id HAVING COUNT(*) > 1"
    ).fetchall()
    assert dup == []


def test_order_independence(golden):
    """Reversing the input order must give an equivalent partition (compared pairwise)."""
    config = GraphClusterConfig(random_seed=42)

    def partition(order: np.ndarray) -> dict:
        embs = golden.embeddings[order]
        imgs = golden.image_ids[order]
        fids = golden.face_ids[order]
        knn_idx, knn_sim = find_adaptive_knn(embs, imgs, config)
        strong_adj, _ = build_two_tier_graph(knn_idx, knn_sim, config)
        labels = constrained_chinese_whispers(len(order), strong_adj, config)
        return {int(fids[i]): labels[i] for i in range(len(order))}

    original = np.arange(len(golden.face_ids))
    first = partition(original)
    second = partition(original[::-1])

    fids = list(first)
    same_first, same_second = set(), set()
    for i in range(len(fids)):
        for j in range(i + 1, len(fids)):
            a, b = fids[i], fids[j]
            if first[a] == first[b]:
                same_first.add((a, b))
            if second[a] == second[b]:
                same_second.add((a, b))

    jaccard = len(same_first & same_second) / len(same_first | same_second)
    assert jaccard >= 0.80, f"Order stability Jaccard {jaccard:.2f} is below 0.80"


def test_manual_assignments_preserved(golden):
    """A user-named person and a user-assigned face are never altered by clustering."""
    locked_face = int(golden.face_ids[5 * FACES_PER_IDENTITY])  # belongs to identity 5
    person_id = golden.db.insert_person(display_name="Person 999", centroid_bytes=b"\x00" * 512)
    golden.db.rename_person(person_id, "Protected Person")
    golden.db.assign_face_to_person(locked_face, person_id, source="user", confidence=1.0)

    before = golden.db.get_face_by_id(locked_face)
    assert before["person_id"] == person_id and before["assign_source"] == "user"

    run_graph_clustering(golden.db, config=GraphClusterConfig(), dry_run=False)

    after = golden.db.get_face_by_id(locked_face)
    person = golden.db.get_person_by_id(person_id)
    assert person is not None, "User-named person was deleted!"
    assert person["display_name"] == "Protected Person", "User-set name was overwritten!"
    assert after["person_id"] == person_id, "Locked face was moved!"
    assert after["assign_source"] == "user", "assign_source was changed from 'user'!"
