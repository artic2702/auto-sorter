# 📚 Auto-Sorter Learning Guide

> **Historical Context:** These guides capture the original M0–M7 milestone notes written as Auto-Sorter's core engine and first UI were built. Several parts of the codebase later evolved beyond M7 — notably sparse graph clustering in `autosorter/core/graph_cluster.py`, M8 Speed Dial and RSS backpressure controls (`autosorter/core/perf.py`), M9 PyInstaller/Inno Setup packaging (`packaging/`), and the redesigned 8-page desktop UI. The original explanations below are preserved for architectural context.

This folder contains detailed study notes for each milestone of the Auto-Sorter project.
Read them in order — each one builds on the previous.

| File | Milestone | What You'll Learn |
|---|---|---|
| [M0_scaffold.md](M0_scaffold.md) | M0 — Scaffold | Project setup, virtual environments, AI models, pytest |
| [M1_scan_and_database.md](M1_scan_and_database.md) | M1 — Scan & Database | SQLite, file walking, thumbnails, threads, Qt signals |
| [M2_face_detection.md](M2_face_detection.md) | M2 — Face Detection | YuNet AI, confidence thresholds, affine transforms, QPainter |
| [M3_faceprints.md](M3_faceprints.md) | M3 — Faceprints | Embeddings, cosine similarity, L2 norm, BLOB storage, matrix search |
| [M4_people_discovery.md](M4_people_discovery.md) | M4 — People Discovery | Incremental clustering, centroids, drift protection, rename |
| [M5_corrections.md](M5_corrections.md) | M5 — Corrections | 1-click merge, not-this-person, reassign, box-click assign |
| [M6_resume_incremental.md](M6_resume_incremental.md) | M6 — Resume & Incremental | Unified pipeline, crash-safe resume, SHA-256 reattach, upsert fix |
| [M7_albums_and_export.md](M7_albums_and_export.md) | M7 — Albums & Safe Export | Virtual smart albums, document classifier heuristics, non-destructive export |

