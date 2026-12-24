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

- [Features](#features)
- [Getting Started (Windows)](#getting-started-windows)
- [How to Use Auto-Sorter](#how-to-use-auto-sorter)
  - [Keyboard Shortcuts](#keyboard-shortcuts)
- [Privacy & Where Your Data Lives](#privacy--where-your-data-lives)
- [Screenshots](#screenshots)
- [Current Scope & Known Limitations](#current-scope--known-limitations)
- [Architecture & Technical Details](#architecture--technical-details)
- [Historical Learning Guides & Contributing](#historical-learning-guides--contributing)
- [License & Third-Party Models](#license--third-party-models)

---

## Features

- **Automatic local face discovery & grouping:** Detects faces on CPU and groups photos by person without cloud uploads or accounts.
- **Protected manual corrections with undo:** Rename people once, merge duplicate cards (with an instant **Undo** toast), move misplaced faces to an existing or brand-new person, hide background strangers, or permanently remove false non-face detections without touching your photo files.
- **Pause, close, and resume anytime:** Scanning saves progress per image in SQLite WAL. Re-scanning skips unchanged files and re-links moved or renamed photos via SHA-256 content hashes without losing your person labels.
- **Zero-copy Smart & Custom Albums:** Automatic views for **Group Photos** (2+ identified people), **Unassigned Faces** (with batch **Recheck** and multi-select reassignment), and **Text & Documents** (fast local screenshot/receipt/slide heuristics), plus custom user albums.
- **Visual face similarity search (`Similar`):** Pick any face to find the closest matching faces across your library ranked by cosine similarity.
- **Virtualized gallery & Favorites:** Smoothly browse large libraries in **Photos** and **Favorites** with hover hearts and multi-select batch actions (favorite, add to album, or copy-export).
- **Dark full-resolution Photo Viewer:** Wheel/button zoom, drag and keyboard panning, clickable face bounding boxes with quick-assign menus, and an expandable file metadata drawer.
- **Instant search:** Debounced top-bar search across named people and smart/custom albums.
- **Safe, resumable folder export:** Copy all or selected people and smart albums into clean Windows-safe folders outside your source library, with automatic `_2`/`_3` filename collision handling and duplicate placement of group photos into each participant's folder.
- **Configurable Speed Dial, themes & storage:** Choose **Follow system**, **Light**, or **Dark** theme; tune background CPU usage (**Quiet**, **Normal**, **Fast**); or store `.autosorter/` on a separate drive/SSD.
- **Broad image & camera RAW support:** JPEG (`.jpg`, `.jpeg`), PNG, BMP, TIFF (`.tif`, `.tiff`), WebP, HEIC/HEIF, and camera RAW formats (`.cr2`, `.cr3`, `.nef`, `.nrw`, `.arw`, `.srf`, `.sr2`, `.dng`, `.raf`, `.orf`, `.rw2`, `.pef`).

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

## How to Use Auto-Sorter

### 1. Choose Your Photo Folder & Scan (`Home`)
1. Launch Auto-Sorter and click **Choose photo folder** on the **Home** screen (or click **Change** anytime later to switch libraries).
2. Click **Scan** to start indexing your folder and its subfolders.
   - Live progress, current stage, percentage, and estimated time remaining appear on **Home** and in the sidebar footer while you browse other views.
   - Click **Cancel** (or close the window) at any time to pause safely — clicking **Resume** later continues from where it stopped.
   - Whenever you add new photos or reorganize subfolders, click **Re-scan** to index only what changed.

### 2. Name, Merge & Refine People (`People`)
1. Open **People** in the left sidebar to see discovered person cards sorted by photo count.
2. **Name a person:** Hover a card and click the rename icon, right-click the card and choose **Rename**, press **`F2`** on a focused card, or open the person and click **Rename**. Type a name and press **`Enter`**. User-set names stay protected on future re-scans.
3. **Merge split cards:** If the same person appears across two cards (for example, different lighting or glasses), click **Merge** (or right-click → **Merge with...**), filter by name, pick the target person, and confirm. Use the **Undo** button on the toast banner if you need to revert immediately.
4. **Clean up individual faces:** Click a person card to open their face grid:
   - Click **Check misplaced** to highlight low-confidence outlier faces for review.
   - Right-click any face for **View full photo**, **Move to new person...**, **Move to existing person...**, **Set as cover photo**, **Not this person** (returns the face to Unassigned), or **Remove face permanently...** (deletes a false non-face box without modifying the photo).
   - For bulk edits, click **Select** to pick multiple faces and use the bottom action bar (**Select all**, **Not this person**, **Remove**, **Shift to person...**, **Clear**).
5. **Hide or remove unwanted cards:**
   - **Hide person:** Right-click a card → **Hide person** (or click the hide icon on hover) to hide passersby from your main grid and **Home**. Restore hidden people anytime under **Settings → Hidden people → Restore**.
   - **Delete person:** Right-click a card → **Delete person** (or open the card and click **Delete**) to either **Remove detections permanently** (ideal for pets, objects, or people you never want re-detected or re-grouped on future re-scans — original photo files on disk are never touched) or **Unassign faces only** (removes the person card and locks those faces in Unassigned so re-scans do not recreate the card).

### 3. Browse Photos, Favorites & Albums (`Photos`, `Favorites`, `Albums`)
- **All Photos & Favorites:** Open **Photos** (or **Favorites**) to scroll your library. Hover any thumbnail and click the **heart** icon to favorite or unfavorite it. Click **Select** to multi-select photos and **Favorite** / **Unfavorite**, **Add to album**, or **Export** copies to a folder.
- **Smart Albums (`Albums`):**
  - **Group Photos:** Every photo containing 2 or more distinct identified people.
  - **Unassigned Faces:** Faces that could not be matched confidently yet. Click **Recheck** after naming/merging people to automatically match remaining faces, click once to select faces for **Shift to person...** or **Remove**, or click a selected face again (or right-click → **View full photo**) to open the full image.
  - **Text & Documents:** Screenshots, receipts, slides, and text graphics separated automatically.
- **Custom Albums:** Click **New album** in **Albums** (or choose **Add to album → New album...** from **Photos**). Right-click any custom album tile to **Rename** or **Delete album** (original files on disk are never touched).

### 4. Inspect Photos, Tag Faces & Search (`Photo Viewer`, `Similar`, Top Bar)
- **Photo Viewer:** Click any photo tile in **Home**, **Photos**, **Favorites**, or **Albums** to open the full-resolution viewer:
  - Toggle **Face tags** (`T`) and click any face box on the image to view its current label, **Assign / Move to person...**, mark **Not this person**, **Set as cover photo**, or launch **Find similar faces**.
  - Zoom with the mouse wheel or toolbar buttons (`+`, `-`, **Fit**), drag to pan when zoomed in, toggle **Favorite** (`F`), or open the **Info** drawer (`I`) for resolution, file size, and path details.
- **Find Similar Faces (`Similar`):** Open **Similar** from the sidebar (or via **Find similar faces** in Photo Viewer) and click a face chip under **Choose a face to match** to inspect the closest visual matches across your library, with one-click **Open photo**.
- **Top-Bar Search:** Type into **Search people or albums** at the top left and press **`Enter`** (or wait 200 ms) to jump straight to a matching person or album.

### 5. Export Organized Folders (`Export`)
1. Open **Export** in the bottom section of the sidebar.
2. **Choose what to copy:** Select **All people** or **Selected people only** (using **Select all** / **Select none** as needed), and optionally include **Group photos (2+ people)**, **Unassigned faces**, and **Text & Documents**.
3. **Choose where to save:** Click **Choose folder...** and pick a destination folder **outside** your active photo folder (exporting inside the source photo folder is blocked so exported copies aren't re-indexed).
4. **Run export:** Click **Start export**. Auto-Sorter copies files into sanitized person/album subfolders, duplicates group photos into each selected participant's folder, resolves filename collisions (`_2`, `_3`), and skips photos that are already there if you run the export again (it keeps a small `.autosorter-export.json` file in the destination to do this quickly; it is safe to delete). Click **Open folder** on the completion toast to view the result in Windows Explorer.

### 6. Adjust Theme, Scan Speed & Data Location (`Settings`)
- **Appearance:** Choose **Follow system**, **Light**, or **Dark**.
- **Scan Speed Dial:**
  - **Quiet** — 1 worker thread for minimal CPU and battery impact while multitasking.
  - **Normal** — half of logical CPU cores for everyday background scanning.
  - **Fast** — all logical CPU cores for large initial imports.
- **Folders:** Switch your active **Photo folder**, or click **Change...** next to **Data folder** to store `.autosorter/` (`library.db`, thumbnails, and logs) in a custom directory (for example on a fast internal SSD when scanning an external hard drive).
- **Hidden people:** Click **Restore** next to any hidden person to show them in **People** again.

### Keyboard Shortcuts

| Where | Shortcut | Action |
|---|---|---|
| **People cards** | `F2` | Rename focused person card |
| **Cards & sidebar rows** | `Enter` / `Space` | Open or activate focused item |
| **Selection & inline edits** | `Esc` | Cancel inline rename / exit selection |
| **Photo Viewer** | `Left` / `Right` | Previous / next photo |
| **Photo Viewer** | `+` (`=`) / `-` / `0` | Zoom in / zoom out / reset to **Fit** |
| **Photo Viewer** | `Shift + Arrow keys` *(or `Up` / `Down`)* | Pan zoomed photo |
| **Photo Viewer** | `T` | Toggle **Face tags** overlay |
| **Photo Viewer** | `I` | Toggle file **Info** drawer |
| **Photo Viewer** | `F` | Toggle **Favorite** on current photo |
| **Photo Viewer** | `Esc` | Close Photo Viewer |

---

## Privacy & Where Your Data Lives

Auto-Sorter stores all library data locally in two places on your PC:

| Location | What is stored | Notes |
|---|---|---|
| `<photo_folder>/.autosorter/` *(or your custom data folder)* | `library.db` (SQLite WAL: paths, hashes, boxes, 128-D embeddings, person labels, favorites, custom albums, hidden people), `thumbs/` (256 px photo thumbnails), `face_thumbs/` (112×112 aligned face-crop thumbnails), `<data_folder>/autosorter.log` (rotating log) | Stored as **unencrypted local files**. A `collections.json` from an earlier version is imported once and then no longer used. Keep `.autosorter/` private and out of shared/public folders or cloud backups if biometric/metadata privacy matters. |
| Windows Registry via Qt `QSettings` (`AutoSorter` / `Auto-Sorter`) | UI preferences (`ui/theme`, `ui/geometry`, `pipeline/speed_mode`) and the folders to reopen at startup (`library/photo_folder`, `library/data_folder`) | Contains the path of your photo folder, but no photo filenames, person names, or face data. |

- **Static network & privacy audit:** Application code ([autosorter/](autosorter)), [tools/](tools), [packaging/](packaging), installer configuration ([packaging/installer.iss](packaging/installer.iss)), and automated checks (`TestOfflineZeroNetworkIntegrity`) contain zero outbound HTTP/socket calls, analytics, or telemetry. (The only desktop-service call in the app opens your local export folder in Windows Explorer via `file://` when you click **Open folder** after exporting.)
- **Verification caveat:** Offline isolation has been verified statically across the codebase, dependencies, and packaging scripts rather than with a live OS packet-capture harness.

---

## Screenshots

No screenshots are bundled yet so personal photos are never published in the repository. If you want to add screenshots before releasing, capture 3–4 views (`Home`, `People`, `Photo Viewer`, and `Export`) using synthetic or public-domain test photos into a `docs/screenshots/` folder and link them with relative paths.

---

## Current Scope & Known Limitations

- **Windows-first desktop app:** Designed and tested on Windows 10/11 (x64); thread-priority helpers and packaging target Windows.
- **Self-contained bundle size:** The PyInstaller distribution is ~338 MB because it embeds Python, PySide6/Qt, OpenCV, `rawpy`, and both ONNX models so it runs standalone without external runtimes.
- **Unencrypted local database:** `.autosorter/library.db` and thumbnails are plain local files protected by your OS account permissions, not encryption at rest.
- **Capture date:** `Newest`/`Oldest` sorting uses the date the camera stored in the photo. Photos without one (screenshots, images from messengers, some RAW formats such as `.cr3` and `.raf`) use the file date. Libraries from older versions get their dates on the next scan.
- **One window per library:** A library can be open in only one running Auto-Sorter at a time (`autosorter.lock` in the data folder), including over a shared network folder.
- **Minimum hardware note:** CPU/memory safeguards (`Quiet` single-worker mode, below-normal thread priority, scans aim to use at most a quarter of the installed memory) target modest PCs, though no physical 4 GB dual-core hardware benchmark has been run.

---

## Architecture & Technical Details

For developers reviewing or extending Auto-Sorter, the codebase separates core indexing/ML from the PySide6 desktop shell:

### Four-Stage Resumable Pipeline

1. **Scan, Reattach & Thumbnails (`scanner.py`, `db.py`, `thumbnailer.py`):** Walks the library with `os.scandir()`, registers supported image/RAW files in SQLite WAL, skips unchanged files by size + mtime, reattaches moved/renamed files via SHA-256 content hashes without losing face labels, and generates 256 px photo thumbnails (with 512 MiB file-size guard, explicit Pillow `DecompressionBombError` rejection, and minimum 1 px panorama clamp).
2. **Detect, Align, Embed & Document Score (`face_detect.py`, `face_crop.py`, `face_embed.py`, `doc_classifier.py`):** Runs YuNet face detection (`face_detection_yunet_2023mar.onnx`) on CPU, aligns detected faces to `112×112` crops stored in `face_thumbs/`, computes SFace 128-D L2-normalized embeddings (`face_recognition_sface_2021dec.onnx`), and scores screenshots/documents using fast thumbnail/filename heuristics.
3. **Catch-Up Embedding Pass (`face_embed.py`):** Computes missing embeddings for any previously detected faces that still lack vectors (for instance after a resumed or earlier scan).
4. **Graph Clustering (`graph_cluster.py`, `cluster.py`):** Builds chunked mutual-*k*NN + support graphs with a same-photo firewall (two faces in one photo cannot merge), preserves `name_is_user_set` and manual face assignments across re-scans, and safely falls back ambiguous faces to **Unassigned**.

### Resource Controls & Thread Lifecycle

- **Speed Dial & Thread Priority ([`perf.py`](autosorter/core/perf.py)):** Configures 1 worker (`Quiet`), half cores (`Normal`), or all cores (`Fast`), lowers Windows worker thread priority (`THREAD_PRIORITY_BELOW_NORMAL`), and uses fewer workers and queued photos where needed to stay around a quarter of the installed memory (about 1 GB on a 4 GB PC).
- **Safe Shutdown (`main_window.py`, `export_page.py`, `photos_page.py`):** Background `QThread` workers use cooperative cancellation plus a deferred window-close check so active threads finish cleanly without ever calling `QThread.terminate()`.

### Repository Layout

```text
auto-sorter/
├── autosorter/
│   ├── __main__.py           # GUI entry point (python -m autosorter)
│   ├── paths.py              # Model & frozen-bundle path resolution
│   ├── logging_setup.py      # Per-library rotating log setup
│   ├── core/                 # Scanner, SQLite WAL DB, thumbnailer, YuNet/SFace, clustering, albums, export
│   ├── app/                  # PySide6 8-page shell, virtualized grid, Photo Viewer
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
