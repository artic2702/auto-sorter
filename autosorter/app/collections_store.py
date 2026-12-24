"""
UI-side persistent collections store (.autosorter/collections.json).

Manages:
- Favorite photos
- Custom user-created albums
- Hidden people

Design constraints:
- Never modifies autosorter/core/.
- Writes atomically (temp file in same directory + fsync + os.replace).
- Keys photos by stable SHA-256 hash when present, with normalized path fallback.
- Tolerates moved or deleted photos gracefully.
- Never overwrites a file it could not read: a damaged file is set aside and the previous
  version (.bak) is used instead.
- Tracks both person_id and associated face_ids for Hidden People so hiding
  survives unprotected re-clustering on re-scan (when person IDs are recreated).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

log = logging.getLogger(__name__)

STORE_FILENAME = "collections.json"
SCHEMA_VERSION = 1


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _photo_key(sha256: Optional[str], path: str) -> str:
    if sha256:
        return f"sha256:{sha256}"
    return f"path:{_norm_path(path)}"


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return default


class CollectionsStore:
    """Persistent store for Favorites, Custom Albums, and Hidden People."""

    def __init__(self, data_folder: Optional[Path] = None) -> None:
        self._data_folder: Optional[Path] = data_folder
        self._favorites: Dict[str, Dict[str, str]] = {}  # key -> {sha256, path}
        self._albums: Dict[str, Dict[str, Any]] = {}     # album_id -> {id, name, items: {key: {sha256, path}}}
        self._hidden_people: Dict[str, Dict[str, Any]] = {}  # str(person_id) -> {person_id, display_name, face_ids}
        self._next_album_seq = 1
        self._unreadable = False  # the file on disk could not be read and is still in place
        self.load_warning: Optional[str] = None  # tell the user after loading, if set
        if data_folder is not None:
            self.load()

    def set_data_folder(self, data_folder: Optional[Path]) -> None:
        self._data_folder = data_folder
        self._favorites.clear()
        self._albums.clear()
        self._hidden_people.clear()
        self._next_album_seq = 1
        self._unreadable = False
        self.load_warning = None
        if data_folder is not None:
            self.load()

    @property
    def store_path(self) -> Optional[Path]:
        if self._data_folder is None:
            return None
        return self._data_folder / STORE_FILENAME

    # ------------------------------------------------------------------
    # Load & Atomic Save
    # ------------------------------------------------------------------

    def load(self) -> None:
        path = self.store_path
        if path is None or not path.is_file():
            return
        try:
            self._read(path)
            return
        except Exception:
            log.exception("Failed to read %s", path)

        self._unreadable = True
        self._set_unreadable_aside(path)
        try:
            self._read(self._backup_path(path))
        except Exception:
            log.exception("No usable backup of %s; starting with empty UI collections", path)
            self.load_warning = (
                "Your favorites, albums and hidden people could not be read. "
                "The damaged file was kept in the data folder."
            )
        else:
            self.load_warning = (
                "Your favorites and albums file was damaged. The previous version was restored, "
                "so your last change may be missing."
            )

    def _read(self, path: Path) -> None:
        """Load collections from path. Raises, leaving the current state alone, if it is invalid."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("collections file is not a JSON object")
        favorites = dict(raw.get("favorites", {}))
        albums = dict(raw.get("albums", {}))
        hidden_people = dict(raw.get("hidden_people", {}))
        next_album_seq = int(raw.get("next_album_seq", len(albums) + 1))
        self._favorites = favorites
        self._albums = albums
        self._hidden_people = hidden_people
        self._next_album_seq = next_album_seq

    @staticmethod
    def _backup_path(path: Path) -> Path:
        return path.with_suffix(".json.bak")

    def _set_unreadable_aside(self, path: Path) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        try:
            os.replace(path, path.with_name(f"{path.stem}.corrupt-{stamp}.json"))
            self._unreadable = False
        except OSError:
            log.exception("Could not set aside unreadable %s", path)

    def save(self) -> None:
        path = self.store_path
        if path is None:
            return
        if self._unreadable:
            # e.g. locked by another program when we loaded it: its content is still unknown
            self._set_unreadable_aside(path)
            if self._unreadable:
                log.error("Not saving collections: %s could not be read or moved", path)
                return
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": SCHEMA_VERSION,
            "next_album_seq": self._next_album_seq,
            "favorites": self._favorites,
            "albums": self._albums,
            "hidden_people": self._hidden_people,
        }
        tmp_path = path.with_suffix(".json.tmp")
        data = json.dumps(payload, indent=2, ensure_ascii=False)
        with open(tmp_path, "w", encoding="utf-8") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if path.is_file():
            shutil.copy2(path, self._backup_path(path))
        os.replace(tmp_path, path)

    # ------------------------------------------------------------------
    # Matching Helpers (tolerate moved / deleted photos)
    # ------------------------------------------------------------------

    @staticmethod
    def _matches_entry(entry: Dict[str, str], sha256: Optional[str], path: str) -> bool:
        e_sha = entry.get("sha256")
        if sha256 and e_sha and sha256 == e_sha:
            return True
        e_path = entry.get("path")
        if path and e_path and _norm_path(path) == _norm_path(e_path):
            return True
        return False

    def _find_entry_key(
        self, mapping: Dict[str, Dict[str, str]], sha256: Optional[str], path: str
    ) -> Optional[str]:
        k = _photo_key(sha256, path)
        if k in mapping:
            return k
        for existing_key, entry in mapping.items():
            if self._matches_entry(entry, sha256, path):
                return existing_key
        return None

    def _resolve_rows(
        self, mapping: Dict[str, Dict[str, str]], image_rows: Iterable[Any]
    ) -> List[Any]:
        """Resolve stored entries against live DB image rows (ignoring missing/deleted)."""
        if not mapping:
            return []
        by_sha: Dict[str, Any] = {}
        by_path: Dict[str, Any] = {}
        for row in image_rows:
            status = _row_get(row, "status", "processed")
            if status == "missing":
                continue
            sha = _row_get(row, "sha256")
            p = _row_get(row, "path", "")
            if sha:
                by_sha[sha] = row
            if p:
                by_path[_norm_path(p)] = row

        matched: List[Any] = []
        seen_ids: Set[Any] = set()
        dirty = False
        for _key, entry in list(mapping.items()):
            row = None
            sha = entry.get("sha256")
            ep = entry.get("path", "")
            if sha and sha in by_sha:
                row = by_sha[sha]
                # Refresh path if the photo was moved and reattached by SHA-256
                new_p = _row_get(row, "path", "")
                if new_p and new_p != ep:
                    entry["path"] = new_p
                    dirty = True
            elif ep and _norm_path(ep) in by_path:
                row = by_path[_norm_path(ep)]
            if row is not None:
                rid = _row_get(row, "id", _row_get(row, "path"))
                if rid not in seen_ids:
                    seen_ids.add(rid)
                    matched.append(row)
        if dirty:
            try:
                self.save()
            except Exception:
                pass
        return matched

    # ------------------------------------------------------------------
    # Favorites
    # ------------------------------------------------------------------

    def is_favorite(self, image_row: Any) -> bool:
        sha = _row_get(image_row, "sha256")
        path = _row_get(image_row, "path", "")
        return self._find_entry_key(self._favorites, sha, path) is not None

    def set_favorite(self, image_row: Any, favorite: bool) -> bool:
        sha = _row_get(image_row, "sha256")
        path = _row_get(image_row, "path", "")
        existing = self._find_entry_key(self._favorites, sha, path)
        if favorite:
            if existing is None:
                k = _photo_key(sha, path)
                self._favorites[k] = {"sha256": sha or "", "path": str(path)}
                self.save()
            return True
        if existing is not None:
            del self._favorites[existing]
            self.save()
        return False

    def toggle_favorite(self, image_row: Any) -> bool:
        new_state = not self.is_favorite(image_row)
        return self.set_favorite(image_row, new_state)

    def add_favorites(self, image_rows: Iterable[Any]) -> int:
        added = 0
        for row in image_rows:
            sha = _row_get(row, "sha256")
            path = _row_get(row, "path", "")
            if self._find_entry_key(self._favorites, sha, path) is None:
                self._favorites[_photo_key(sha, path)] = {
                    "sha256": sha or "",
                    "path": str(path),
                }
                added += 1
        if added:
            self.save()
        return added

    def remove_favorites(self, image_rows: Iterable[Any]) -> int:
        removed = 0
        for row in image_rows:
            sha = _row_get(row, "sha256")
            path = _row_get(row, "path", "")
            existing = self._find_entry_key(self._favorites, sha, path)
            if existing is not None:
                del self._favorites[existing]
                removed += 1
        if removed:
            self.save()
        return removed

    def favorite_count(self, image_rows: Optional[Iterable[Any]] = None) -> int:
        if image_rows is None:
            return len(self._favorites)
        return len(self.resolve_favorites(image_rows))

    def resolve_favorites(self, image_rows: Iterable[Any]) -> List[Any]:
        return self._resolve_rows(self._favorites, image_rows)

    def favorite_keys_for_rows(self, image_rows: Iterable[Any]) -> Set[Any]:
        """Return set of row IDs (or paths) that are favorited for fast delegate lookup."""
        return {_row_get(r, "id", _row_get(r, "path")) for r in self.resolve_favorites(image_rows)}

    # ------------------------------------------------------------------
    # Custom Albums
    # ------------------------------------------------------------------

    def list_albums(self) -> List[Dict[str, Any]]:
        return [
            {
                "id": aid,
                "name": info["name"],
                "count": len(info.get("items", {})),
            }
            for aid, info in self._albums.items()
        ]

    def create_album(self, name: str, initial_rows: Iterable[Any] = ()) -> str:
        clean = name.strip() or f"Album {self._next_album_seq}"
        aid = f"album_{self._next_album_seq}"
        self._next_album_seq += 1
        items: Dict[str, Dict[str, str]] = {}
        for row in initial_rows:
            sha = _row_get(row, "sha256")
            path = _row_get(row, "path", "")
            items[_photo_key(sha, path)] = {"sha256": sha or "", "path": str(path)}
        self._albums[aid] = {"id": aid, "name": clean, "items": items}
        self.save()
        return aid

    def rename_album(self, album_id: str, new_name: str) -> None:
        if album_id in self._albums and new_name.strip():
            self._albums[album_id]["name"] = new_name.strip()
            self.save()

    def delete_album(self, album_id: str) -> Optional[Dict[str, Any]]:
        removed = self._albums.pop(album_id, None)
        if removed is not None:
            self.save()
        return removed

    def restore_album(self, album_data: Dict[str, Any]) -> None:
        aid = album_data.get("id")
        if aid:
            self._albums[aid] = album_data
            self.save()

    def add_to_album(self, album_id: str, image_rows: Iterable[Any]) -> int:
        album = self._albums.get(album_id)
        if album is None:
            return 0
        items = album.setdefault("items", {})
        added = 0
        for row in image_rows:
            sha = _row_get(row, "sha256")
            path = _row_get(row, "path", "")
            if self._find_entry_key(items, sha, path) is None:
                items[_photo_key(sha, path)] = {"sha256": sha or "", "path": str(path)}
                added += 1
        if added:
            self.save()
        return added

    def remove_from_album(self, album_id: str, image_rows: Iterable[Any]) -> int:
        album = self._albums.get(album_id)
        if album is None:
            return 0
        items = album.get("items", {})
        removed = 0
        for row in image_rows:
            sha = _row_get(row, "sha256")
            path = _row_get(row, "path", "")
            k = self._find_entry_key(items, sha, path)
            if k is not None:
                del items[k]
                removed += 1
        if removed:
            self.save()
        return removed

    def resolve_album_photos(self, album_id: str, image_rows: Iterable[Any]) -> List[Any]:
        album = self._albums.get(album_id)
        if album is None:
            return []
        return self._resolve_rows(album.get("items", {}), image_rows)

    # ------------------------------------------------------------------
    # Hidden People (ID + face-overlap resilient across re-scans)
    # ------------------------------------------------------------------

    def hide_person(
        self, person_id: int, display_name: str, face_ids: Optional[List[int]] = None
    ) -> None:
        self._hidden_people[str(person_id)] = {
            "person_id": int(person_id),
            "display_name": display_name,
            "face_ids": list(face_ids or []),
        }
        self.save()

    def unhide_person(self, key_or_person_id: Any) -> None:
        k = str(key_or_person_id)
        if k in self._hidden_people:
            del self._hidden_people[k]
            self.save()
            return
        for entry_key, info in list(self._hidden_people.items()):
            if info.get("person_id") == key_or_person_id:
                del self._hidden_people[entry_key]
                self.save()
                return

    def list_hidden_people(self) -> List[Dict[str, Any]]:
        return list(self._hidden_people.values())

    def is_person_hidden(
        self, person_id: int, person_face_ids: Optional[Set[int]] = None
    ) -> bool:
        if str(person_id) in self._hidden_people:
            return True
        if person_face_ids:
            for key, info in list(self._hidden_people.items()):
                stored_faces = set(info.get("face_ids") or [])
                if not stored_faces:
                    continue
                overlap = len(stored_faces & person_face_ids)
                if overlap >= max(1, len(stored_faces) // 2):
                    # Update person_id after unprotected re-cluster
                    if key != str(person_id):
                        del self._hidden_people[key]
                        self._hidden_people[str(person_id)] = {
                            "person_id": int(person_id),
                            "display_name": info.get("display_name", ""),
                            "face_ids": list(person_face_ids),
                        }
                        try:
                            self.save()
                        except Exception:
                            pass
                    return True
        return False

    def filter_visible_persons(
        self, persons: List[Any], face_ids_by_person: Optional[Dict[int, Set[int]]] = None
    ) -> Tuple[List[Any], int]:
        """Return (visible_persons, hidden_count)."""
        visible: List[Any] = []
        hidden_count = 0
        for p in persons:
            pid = p["id"]
            fids = face_ids_by_person.get(pid) if face_ids_by_person else None
            if self.is_person_hidden(pid, fids):
                hidden_count += 1
            else:
                visible.append(p)
        return visible, hidden_count
