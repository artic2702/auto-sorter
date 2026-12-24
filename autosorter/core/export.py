"""
Safe file export engine — copies photos into organized person folders.

=== WHAT IS THIS FILE? (M7) ===
The export engine reads the Auto-Sorter database and copies photos into
a clean folder structure organized by person. Group photos are copied
into each participant's folder. Source files are NEVER modified or deleted.

=== EXPORT FOLDER STRUCTURE ===
    Export Target/
    ├── Alex/
    │   ├── IMG_2611.jpg
    │   ├── IMG_2612.jpg        ← group photo (also appears in Mom/)
    │   └── ...
    ├── Mom/
    │   ├── IMG_2612.jpg        ← same group photo
    │   └── ...
    ├── Group Photos/
    │   ├── IMG_2620.jpg
    │   └── ...
    ├── Unknown/
    │   └── ...
    └── Text & Documents/
        ├── Screenshot_2024.png
        └── ...

=== SAFETY GUARANTEES ===
1. Source files are opened read-only (shutil.copy2 reads + writes to dest).
2. No source path is ever passed to os.remove, os.replace, or shutil.move.
3. Files are copied to a temporary name and renamed when complete, so an
   interrupted export never leaves a damaged photo behind.
4. Re-running export skips photos that are already at the destination
   (see _place_file) and never overwrites an existing file.
5. A photo that cannot be copied is reported; the rest are still exported.
"""

import errno
import hashlib
import json
import logging
import os
import shutil
import stat
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from autosorter.core.db import Database

log = logging.getLogger(__name__)

MANIFEST_NAME = ".autosorter-export.json"
GROUP_FOLDER = "Group Photos"
UNKNOWN_FOLDER = "Unknown"
DOCS_FOLDER = "Text & Documents"

# Windows refuses to create files/folders named after legacy DOS devices (with or without an
# extension), e.g. a person called "CON" or "nul".
_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

# Keep person folder names comfortably short so full export paths stay below Windows' MAX_PATH.
_MAX_FOLDER_NAME_LEN = 120


def is_inside_library(dest: Path, photo_folder: Optional[Path]) -> bool:
    """True if exporting to dest would put copies where the next scan finds them as new photos."""
    if photo_folder is None:
        return False
    try:
        return dest.resolve().is_relative_to(photo_folder.resolve())
    except OSError:
        return False


def _safe_folder_name(name: str) -> str:
    """
    Sanitize a person display name for use as a folder name on Windows.

    Windows forbids these characters in folder names:
        \\ / : * ? \" < > |
    We also strip leading/trailing whitespace and dots (Windows quirk:
    folder names cannot end with a dot), remove control characters, cap the length, and
    prefix reserved device names (CON, NUL, COM1, ...) with an underscore.

    Args:
        name: The raw display name (e.g., "Person 1", "Mom ❤️").

    Returns:
        A filesystem-safe folder name.
    """
    # Control characters (\x00-\x1f) are illegal in Windows paths: drop them
    safe = "".join(ch for ch in name if ord(ch) >= 32)

    # Replace forbidden characters with underscores
    forbidden = r'\/:*?"<>|'
    for char in forbidden:
        safe = safe.replace(char, "_")

    # Strip leading/trailing whitespace and dots, cap the length, and strip again
    # (truncating can expose a trailing space or dot)
    safe = safe.strip().strip(".")[:_MAX_FOLDER_NAME_LEN].rstrip(" .")

    # Fall back to "Unknown" if the name is empty after sanitization
    if not safe:
        return "Unknown"

    # Reserved device names are reserved even with an extension ("CON.txt"), so test the part
    # before the first dot
    if safe.split(".")[0].strip().upper() in _WINDOWS_RESERVED_NAMES:
        safe = "_" + safe
    return safe


def _unique_dest_path(dest_folder: Path, filename: str) -> Path:
    """
    Generate a unique destination file path, handling filename collisions.

    If 'IMG_2611.jpg' already exists in dest_folder, try 'IMG_2611_2.jpg',
    then 'IMG_2611_3.jpg', etc.

    Args:
        dest_folder: The target folder to place the file in.
        filename:    The original filename.

    Returns:
        A Path that does not yet exist in dest_folder.
    """
    dest = dest_folder / filename
    if not dest.exists():
        return dest

    # Split filename into stem and suffix: "IMG_2611.jpg" → ("IMG_2611", ".jpg")
    stem = Path(filename).stem
    suffix = Path(filename).suffix

    # Try incrementing suffixes: _2, _3, _4, ...
    counter = 2
    while True:
        candidate = dest_folder / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def copy_file_atomic(src: Path, dest: Path) -> None:
    """
    Copy src to dest so that a file under its final name is always complete.

    The bytes go to '<dest>.part' first and are renamed once the copy has finished. If the app is
    killed or the disk fills up, only the .part file is affected, never a finished-looking photo.
    """
    part = dest.with_name(dest.name + ".part")
    _discard(part)  # left over from an interrupted copy
    try:
        shutil.copy2(str(src), str(part))
        os.replace(part, dest)
    except BaseException:
        try:
            _discard(part)
        except OSError:
            log.warning("Could not remove partial copy %s", part)
        raise


def _discard(part: Path) -> None:
    if part.exists():
        os.chmod(part, stat.S_IWRITE)  # copies of read-only photos are read-only too
        part.unlink()


def _same_content(a: Path, b: Path) -> bool:
    with open(a, "rb") as fa, open(b, "rb") as fb:
        while True:
            chunk = fa.read(1024 * 1024)
            if chunk != fb.read(1024 * 1024):
                return False
            if not chunk:
                return True


class _ExportManifest:
    """
    Remembers which photo each exported file came from, so re-exporting is fast.

    It is only a shortcut: without it (or if it is damaged) files are compared by content instead.
    Keys are hashes, so an export handed to someone else does not reveal the original folders.
    """

    def __init__(self, export_root: Path) -> None:
        self._path = export_root / MANIFEST_NAME
        self._files: Dict[str, list] = {}
        self._dirty = False
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            self._files = dict(raw["files"])
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("Ignoring unreadable export manifest %s", self._path)

    @staticmethod
    def _key(folder: Path, src: Path, src_stat: os.stat_result) -> str:
        ident = "|".join((
            folder.name, os.path.normcase(str(src)),
            str(src_stat.st_size), str(src_stat.st_mtime_ns),
        ))
        return hashlib.sha256(ident.encode("utf-8", "surrogatepass")).hexdigest()

    def has(self, folder: Path, src: Path, src_stat: os.stat_result) -> bool:
        """True if this exact photo is in folder and the exported copy is still as we left it."""
        try:
            name, size, mtime_ns = self._files[self._key(folder, src, src_stat)]
            st = (folder / name).stat()
        except (KeyError, ValueError, TypeError, OSError):
            return False
        return st.st_size == size and st.st_mtime_ns == mtime_ns

    def record(self, src: Path, src_stat: os.stat_result, dest: Path) -> None:
        st = dest.stat()
        self._files[self._key(dest.parent, src, src_stat)] = [dest.name, st.st_size, st.st_mtime_ns]
        self._dirty = True

    def save(self) -> None:
        if not self._dirty:
            return
        tmp = self._path.with_name(self._path.name + ".tmp")
        try:
            tmp.write_text(json.dumps({"version": 1, "files": self._files}), encoding="utf-8")
            os.replace(tmp, self._path)
        except OSError:
            log.warning("Could not save export manifest %s", self._path, exc_info=True)


def _place_file(src: Path, folder: Path, manifest: _ExportManifest) -> bool:
    """Make sure folder contains src. Returns True if it was copied, False if already there."""
    src_stat = src.stat()
    if manifest.has(folder, src, src_stat):
        return False

    # Same name does not mean same photo (two cameras both produce IMG_0001.jpg), and same size
    # does not either (uncompressed RAW), so existing files are compared by content.
    counter = 1
    dest = folder / src.name
    while dest.exists():
        if dest.stat().st_size == src_stat.st_size and _same_content(src, dest):
            manifest.record(src, src_stat, dest)
            return False
        counter += 1
        dest = folder / f"{src.stem}_{counter}{src.suffix}"

    copy_file_atomic(src, dest)
    manifest.record(src, src_stat, dest)
    return True


def _person_folder_names(persons) -> Dict[int, str]:
    """
    Give every person their own folder, even when two people share a name ("Alex", "Alex (2)").

    Pass ALL persons, not just the exported ones: names are handed out in id order, so a person
    keeps the same folder whichever selection is exported.
    """
    used = {GROUP_FOLDER.casefold(), UNKNOWN_FOLDER.casefold(), DOCS_FOLDER.casefold()}
    names: Dict[int, str] = {}
    for p in sorted(persons, key=lambda p: p["id"]):
        base = name = _safe_folder_name(p["display_name"])
        n = 2
        while name.casefold() in used:
            name = f"{base} ({n})"
            n += 1
        used.add(name.casefold())
        names[p["id"]] = name
    return names


def _stops_export(exc: OSError, export_root: Path) -> bool:
    """True for problems every following file would hit too: disk full, destination gone."""
    return (
        exc.errno == errno.ENOSPC
        or getattr(exc, "winerror", None) in (39, 112)  # ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL
        or not export_root.is_dir()
    )


def export_library(
    db: Database,
    export_root: Path,
    person_ids: Optional[List[int]] = None,
    include_group: bool = True,
    include_unknown: bool = True,
    include_docs: bool = True,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Any]:
    """
    Export the photo library into organized person folders.

    This is the core export function. It reads persons from the database,
    creates a folder for each person, and copies their photos into the
    corresponding folders. Group photos are copied into each participant's
    folder so every person's folder is complete.

    Args:
        db:                The database connection.
        export_root:       The root folder to export into (e.g., D:\\Export).
        person_ids:        Optional list of specific person database IDs to export.
                           If None, ALL persons in the database are exported. People hidden in
                           the UI are only known to the UI, so it must pass the ids it wants.
        include_group:     If True, also create a "Group Photos" folder.
        include_unknown:   If True, export photos with unknown faces.
        include_docs:      If True, export screenshots/documents.
        progress_callback: Optional callback(done, total, detail) for progress.
        cancel_check:      Optional callback() -> bool. Return True to cancel.

    Returns:
        Dict with counts: {"persons_exported", "files_copied", "files_skipped", "files_failed",
                           "group_photos", "unknown_photos", "doc_photos"}
        and "failed_files", the source paths that could not be copied.

    Raises:
        OSError: if the export cannot continue at all (disk full, destination unavailable).

    Safety:
        Source files are NEVER modified, moved, or deleted. Only copy operations.
    """
    result: Dict[str, Any] = {
        "persons_exported": 0,
        "files_copied": 0,
        "files_skipped": 0,
        "files_failed": 0,
        "failed_files": [],
        "group_photos": 0,
        "unknown_photos": 0,
        "doc_photos": 0,
    }

    export_root.mkdir(parents=True, exist_ok=True)

    all_persons = db.get_all_persons()
    folder_names = _person_folder_names(all_persons)
    wanted = None if person_ids is None else set(person_ids)

    # Plan every folder first so the progress bar knows the total:
    # (folder name, source paths, progress text, extra counter to increase per copied file)
    plan: List[Tuple[str, List[str], str, Optional[str]]] = []
    for p in all_persons:
        if wanted is None or p["id"] in wanted:
            name = folder_names[p["id"]]
            paths = [img["path"] for img in db.get_images_for_person(p["id"])]
            plan.append((name, paths, f"Exporting {name}…", None))
    person_folder_count = len(plan)

    if include_group:
        paths = [img["path"] for img in db.get_group_photos()]
        plan.append((GROUP_FOLDER, paths, "Exporting Group Photos…", "group_photos"))
    if include_unknown:
        # One photo can hold several unknown faces; dict.fromkeys drops the repeats
        paths = list(dict.fromkeys(f["image_path"] for f in db.get_unknown_faces()))
        plan.append((UNKNOWN_FOLDER, paths, "Exporting Unknown…", "unknown_photos"))
    if include_docs:
        paths = [img["path"] for img in db.get_text_and_docs()]
        plan.append((DOCS_FOLDER, paths, "Exporting Documents…", "doc_photos"))

    total_work = sum(len(paths) for _name, paths, _detail, _counter in plan)
    done = 0
    cancelled = cancel_check or (lambda: False)
    manifest = _ExportManifest(export_root)

    try:
        for index, (name, paths, detail, counter) in enumerate(plan):
            if cancelled():
                break
            is_person = index < person_folder_count
            if not paths and not is_person:
                continue  # no empty "Group Photos" etc. folders

            folder = export_root / name
            folder.mkdir(parents=True, exist_ok=True)

            for path in paths:
                if cancelled():
                    break
                done += 1
                src = Path(path)
                if not src.is_file():
                    continue

                try:
                    copied = _place_file(src, folder, manifest)
                except OSError as e:
                    if _stops_export(e, export_root):
                        raise
                    log.warning("Could not export %s", src, exc_info=True)
                    result["files_failed"] += 1
                    result["failed_files"].append(str(src))
                else:
                    if copied:
                        result["files_copied"] += 1
                        if counter:
                            result[counter] += 1
                    else:
                        result["files_skipped"] += 1

                if progress_callback:
                    progress_callback(done, total_work, detail)

            if is_person:
                result["persons_exported"] += 1
    finally:
        manifest.save()

    return result
