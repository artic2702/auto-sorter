# Auto-Sorter

**A private, offline photo organizer for Windows — keep your photos on your own PC.**

Most photo tools ask you to upload years of family memories to someone else's cloud just to group photos by person or find pictures of a specific face. Auto-Sorter was built for a simpler idea: your photos should stay on your computer, under your control, while still being easy to organize.

Point Auto-Sorter at a folder of photos on your Windows PC. It scans your library locally on your CPU, groups faces into people, lets you name or merge people once, separates screenshots and documents into their own smart album, and creates organized photo copies only when you explicitly export. Your original files are never modified, and your photos are never uploaded to cloud services.

### Core Principles

- **Privacy and local ownership by design:** Photo indexes, thumbnails, and face groupings stay inside a local `.autosorter/` folder on your own drive rather than on external servers or behind an online account. *(Local files are stored unencrypted on your drive — offline-only means no cloud or network transfer, not disk encryption.)*
- **Completely offline at runtime:** Once installed, Auto-Sorter works without an internet connection. No cloud backend, no sign-in, no analytics, and no update checks.
- **Practical on everyday Windows PCs:** Face detection and recognition run locally on a standard CPU using bundled models — no dedicated GPU, no Docker stack, and no external database server. Background workers run at below-normal priority with a Speed Dial (`Quiet`, `Normal`, `Fast`) and memory backpressure. *(Lightweight here describes modest hardware and CPU/RAM behavior rather than a tiny download: the self-contained Windows bundle is ~338 MB because it packages Python, Qt, OpenCV, RAW support, and both AI models so nothing extra is needed at runtime.)*
- **Non-destructive and human-in-the-loop:** Organization is virtual by default. Your renames, merges, reassignments, and hidden people are preserved across re-scans, and files are only copied when you explicitly export.

---

## Contents

- [What You Can Do](#what-you-can-do)
- [Privacy & Where Your Data Lives](#privacy--where-your-data-lives)
- [Getting Started (Windows)](#getting-started-windows)
- [Screenshots](#screenshots)
- [Current Scope & Known Limitations](#current-scope--known-limitations)
- [Architecture & Technical Details](#architecture--technical-details)
- [Historical Learning Guides & Contributing](#historical-learning-guides--contributing)
- [License & Third-Party Models](#license--third-party-models)

---

## What You Can Do

Auto-Sorter organizes a chosen photo folder across eight views plus a full-resolution viewer:

- **Home:** Pick a photo folder, start or pause a scan with live progress and ETA, and jump straight into recent photos and discovered people.
- **Photos & Favorites:** Browse your entire library (or favorited shots) in a virtualized grid with hover hearts and multi-select bulk actions (favorite, add to album, or copy-export).
- **People:** View clustered person cards, rename people cleanly (user-chosen names stay protected on future re-scans), merge duplicate clusters with undo support, hide people, or split/reassign individual faces.
- **Albums:** Browse automatic smart albums (**Group Photos**, **Unassigned Faces**, and **Text & Documents**) alongside custom user-created albums. Unassigned Faces supports batch reassignment and removing unwanted non-face detections without touching image files.
- **Similar:** Find visually similar faces across your library for any chosen face or person.
- **Export:** Copy selected people or smart albums into clean external folders (with Windows-safe folder names, collision handling, resumable copies, and duplicate placement of group photos into each selected person's folder). Exporting into your original photo folder is blocked.
- **Settings:** Switch light/dark/system theme, adjust scan Speed Dial (`Quiet`, `Normal`, `Fast`), or choose a custom data-storage location for `.autosorter/`.
- **Photo Viewer & Search:** Double-click any photo for wheel/button zoom, panning, metadata inspection, clickable face tags, and a debounced top-bar search across people and albums.

**Supported formats:** JPEG (`.jpg`, `.jpeg`), PNG, BMP, TIFF (`.tif`, `.tiff`), WebP, HEIC/HEIF, and camera RAW formats (`.cr2`, `.cr3`, `.nef`, `.nrw`, `.arw`, `.srf`, `.sr2`, `.dng`, `.raf`, `.orf`, `.rw2`, `.pef`).

---

## Privacy & Where Your Data Lives

Auto-Sorter stores all library data locally in two places on your PC:

| Location | What is stored | Notes |
|---|---|---|
| `<photo_folder>/.autosorter/` *(or your custom data folder)* | `library.db` (SQLite WAL: paths, hashes, boxes, 128-D embeddings, person labels), `thumbs/` (256 px photo thumbnails), `face_thumbs/` (112×112 aligned face-crop thumbnails), `collections.json` (favorites, custom albums, hidden people), `<data_folder>/autosorter.log` (rotating log) | Stored as **unencrypted local files**. Keep `.autosorter/` private and out of shared/public folders or cloud backups if biometric/metadata privacy matters. |
| Windows Registry via Qt `QSettings` (`AutoSorter` / `Auto-Sorter`) | Only 3 UI preferences: `ui/theme`, `ui/geometry`, `pipeline/speed_mode` | No photo paths, filenames, person names, or face data are written here. |

- **Static network & privacy audit:** Application code ([autosorter/](autosorter)), [tools/](tools), [packaging/](packaging), installer configuration ([packaging/installer.iss](packaging/installer.iss)), and automated checks (`TestOfflineZeroNetworkIntegrity`) contain zero outbound HTTP/socket calls, analytics, or telemetry. (The only desktop-service call in the app opens your local export folder in Windows Explorer via `file://` when you click **Open folder** after exporting.)
- **Verification caveat:** Offline isolation has been verified statically across the codebase, dependencies, and packaging scripts rather than with a live OS packet-capture harness.

---

## Getting Started (Windows)

### Prerequisites
- Windows 10 or 11 (64-bit)
- Python 3.12 (`>=3.12,<3.13`) if running or building from source

### Option 1: Run from Source

Installing Python dependencies via `pip` requires a one-time internet connection; after installation, Auto-Sorter runs 100% offline.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install --no-deps -e .
python -m autosorter
```

### Option 2: Build a Standalone Windows Bundle

Packaging scripts are included in [packaging/](packaging):

```powershell
pip install ".[build]"
python packaging/build.py --skip-installer
```

This builds a self-contained onedir bundle in `dist/AutoSorter/` (`AutoSorter.exe` plus both bundled ONNX models). If you also have **Inno Setup 6** (`ISCC.exe`) installed locally, omit `--skip-installer` (`python packaging/build.py`) to compile the offline Windows installer in `dist/installer/`.

---

## Screenshots

No screenshots are bundled yet so personal photos are never published in the repository. If you want to add screenshots before releasing, capture 3–4 views (`Home`, `People`, `Photo Viewer`, and `Export`) using synthetic or public-domain test photos into a `docs/screenshots/` folder and link them with relative paths.

---

## Current Scope & Known Limitations

- **Windows-first desktop app:** Designed and tested on Windows 10/11 (x64); thread-priority helpers and packaging target Windows.
- **Self-contained bundle size:** The PyInstaller distribution is ~338 MB because it embeds Python, PySide6/Qt, OpenCV, `rawpy`, and both ONNX models so it runs standalone without external runtimes.
- **Unencrypted local database:** `.autosorter/library.db` and thumbnails are plain local files protected by your OS account permissions, not encryption at rest.
- **Capture date (`taken_at`) not yet populated:** EXIF date extraction is reserved in the database schema; when `taken_at` is `NULL`, `Newest`/`Oldest` sorting falls back to database insertion order (`images.id`) rather than file modification time, while `Name` sorts by filename.
- **Last folder not persisted:** Choosing the active photo folder at launch is explicit each session rather than auto-reopening the last library.
- **Minimum hardware note:** CPU/memory safeguards (`Quiet` single-worker mode, below-normal thread priority, 1.2–1.5 GB RSS backpressure) target modest PCs, though no physical 4 GB dual-core hardware benchmark has been run.

---

## Architecture & Technical Details

For developers reviewing or extending Auto-Sorter, the codebase separates core indexing/ML from the PySide6 desktop shell:

### Four-Stage Resumable Pipeline

1. **Scan, Reattach & Thumbnails (`scanner.py`, `db.py`, `thumbnailer.py`):** Walks the library with `os.scandir()`, registers supported image/RAW files in SQLite WAL, skips unchanged files by size + mtime, reattaches moved/renamed files via SHA-256 content hashes without losing face labels, and generates 256 px photo thumbnails (with 512 MiB file-size guard, explicit Pillow `DecompressionBombError` rejection, and minimum 1 px panorama clamp).
2. **Detect, Align, Embed & Document Score (`face_detect.py`, `face_crop.py`, `face_embed.py`, `doc_classifier.py`):** Runs YuNet face detection (`face_detection_yunet_2023mar.onnx`) on CPU, aligns detected faces to `112×112` crops stored in `face_thumbs/`, computes SFace 128-D L2-normalized embeddings (`face_recognition_sface_2021dec.onnx`), and scores screenshots/documents using fast thumbnail/filename heuristics.
3. **Catch-Up Embedding Pass (`face_embed.py`):** Computes missing embeddings for any previously detected faces that still lack vectors (for instance after a resumed or earlier scan).
4. **Graph Clustering (`graph_cluster.py`, `cluster.py`):** Builds chunked mutual-*k*NN + support graphs with a same-photo firewall (two faces in one photo cannot merge), preserves `name_is_user_set` and manual face assignments across re-scans, and safely falls back ambiguous faces to **Unassigned**.

### Resource Controls & Thread Lifecycle

- **Speed Dial & Thread Priority ([`perf.py`](autosorter/core/perf.py)):** Configures 1 worker (`Quiet`), half cores (`Normal`), or all cores (`Fast`), lowers Windows worker thread priority (`THREAD_PRIORITY_BELOW_NORMAL`), and applies producer backpressure against `1.2 GB` soft / `1.5 GB` hard RSS thresholds.
- **Safe Shutdown (`main_window.py`, `export_page.py`, `photos_page.py`):** Background `QThread` workers use cooperative cancellation plus a deferred window-close check so active threads finish cleanly without ever calling `QThread.terminate()`.

### Repository Layout

```text
auto-sorter/
├── autosorter/
│   ├── __main__.py           # GUI entry point (python -m autosorter)
│   ├── paths.py              # Model & frozen-bundle path resolution
│   ├── logging_setup.py      # Per-library rotating log setup
│   ├── core/                 # Scanner, SQLite WAL DB, thumbnailer, YuNet/SFace, clustering, export
│   ├── app/                  # PySide6 8-page shell, virtualized grid, Photo Viewer, collections
│   └── models/               # Bundled YuNet & SFace ONNX models + model licenses
├── packaging/                # PyInstaller spec, automated build script, icon generator, Inno Setup script
├── tests/                    # Automated pytest suite (unit, clustering, image safety, headless UI)
├── tools/                    # Standalone synthetic performance benchmark CLI
├── docs/learning/            # Historical M0–M7 milestone learning guides
└── .github/                  # CI workflow, issue templates, PR checklist
```

### Development, Linting & Tests

```powershell
pip install -r requirements-dev.txt
pip install --no-deps -e .
ruff check autosorter tests tools packaging
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -q
python tools/benchmark.py --help
```

---

## Historical Learning Guides & Contributing

- **Engineering history:** [docs/learning/README.md](docs/learning/README.md) preserves the original M0–M7 milestone notes explaining the foundational concepts (with historical context noting where later graph clustering, resource controls, and the 8-page UI evolved).
- **Contributing & security:** See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) before opening a pull request or reporting an issue.

---

## License & Third-Party Models

- **Auto-Sorter code:** All rights reserved until a repository license is finalized by the maintainer.
- **Bundled AI model weights** in [autosorter/models/](autosorter/models):
  - **YuNet (`face_detection_yunet_2023mar.onnx`):** MIT License ([LICENSE-yunet.txt](autosorter/models/LICENSE-yunet.txt))
  - **SFace (`face_recognition_sface_2021dec.onnx`):** Apache-2.0 License ([LICENSE-sface.txt](autosorter/models/LICENSE-sface.txt))
