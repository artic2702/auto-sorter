"""Edits the user makes while faces are being grouped must win."""
import numpy as np

from autosorter.core import graph_cluster
from autosorter.core.db import Database


def test_edits_made_while_clustering_runs_are_kept(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    path = tmp_path / "t.db"
    with Database(path) as db:
        faces = {}
        for who in "ABC":
            base = rng.normal(size=128)
            faces[who] = []
            for i in range(8):
                v = base + rng.normal(0, 0.02, 128)
                image_id = db.upsert_image(f"/{who}{i}.jpg", 1, 1.0, status="processed")
                fid = db.insert_face(image_id, 0, 0, 50, 50, 0.99, quality=0.9)
                db.update_embedding(fid, (v / np.linalg.norm(v)).astype(np.float32).tobytes())
                faces[who].append(fid)
        graph_cluster.run_graph_clustering(db)
        mum = db.get_face_by_id(faces["A"][0])["person_id"]
        moved, removed, deleted = faces["B"][:3]

        real = graph_cluster.find_adaptive_knn

        def user_edits_meanwhile(*args):
            with Database(path) as ui:  # the UI uses its own connection
                ui.rename_person(mum, "Mum")
                ui.reassign_face(moved, mum)
                ui.unassign_face(removed)
                ui._conn.execute("DELETE FROM faces WHERE id = ?", (deleted,))
                ui._conn.commit()
            return real(*args)

        monkeypatch.setattr(graph_cluster, "find_adaptive_knn", user_edits_meanwhile)
        graph_cluster.run_graph_clustering(db)

        assert db.get_person_by_id(mum)["display_name"] == "Mum"
        assert {f["id"] for f in db.get_faces_for_person(mum)} == {*faces["A"], moved}
        assert db.get_person_by_id(mum)["face_count"] == 9
        assert db.get_face_by_id(moved)["assign_source"] == "user"
        assert db.get_face_by_id(removed)["person_id"] is None
        assert db.get_face_by_id(deleted) is None
        # Everyone else is still grouped as usual
        assert len({db.get_face_by_id(f)["person_id"] for f in faces["B"][3:]}) == 1
        assert len({db.get_face_by_id(f)["person_id"] for f in faces["C"]}) == 1
        assert db.count_persons() == 3
