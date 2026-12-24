"""
Favorites, custom albums and hidden people, stored in library.db.

Nothing is kept in memory, so every window sees the same state and none can overwrite another's
changes with an older copy.

- Photos are recognised by their content (SHA-256) or else by their path, so they stay in their
  albums when they are moved or edited.
- A hidden person is also recognised by their faces, because unnamed people can get a new ID when
  a scan groups the faces again.
- Earlier versions used a collections.json file. It is imported once and then left as it is.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

from autosorter.core.db import Database

log = logging.getLogger(__name__)

_FAVORITES = 0  # the album_id of favorites; custom albums count from 1

# One photo in one album. A photo without a hash passes NULL, which never matches.
# Two lookups, because with "path = ? OR sha256 = ?" SQLite reads the whole album.
_SAME_PHOTO = (
    "id IN (SELECT id FROM album_photos WHERE album_id = ?1 AND path = ?2 "
    "UNION ALL SELECT id FROM album_photos WHERE album_id = ?1 AND sha256 = ?3)"
)

_IMPORTED = "collections_imported"  # meta key


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.normpath(str(path)))


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    try:
        return row[key]
    except (KeyError, IndexError, TypeError):
        return default


def _identity(row: Any) -> Tuple[Optional[str], Optional[str]]:
    """(path, hash) of a photo as they are stored."""
    path = _row_get(row, "path")
    return (_norm_path(path) if path else None), (_row_get(row, "sha256") or None)


def _add(db: Database, album_id: int, photos: Iterable[Any]) -> int:
    return sum(
        db._conn.execute(
            "INSERT INTO album_photos (album_id, path, sha256) SELECT ?1, ?2, ?3 "
            f"WHERE NOT EXISTS (SELECT 1 FROM album_photos WHERE {_SAME_PHOTO})",
            (album_id, *_identity(photo)),
        ).rowcount
        for photo in photos
    )


def _remove(db: Database, album_id: int, photos: Iterable[Any]) -> int:
    return sum(
        db._conn.execute(
            f"DELETE FROM album_photos WHERE {_SAME_PHOTO}", (album_id, *_identity(photo))
        ).rowcount
        for photo in photos
    )


class CollectionsStore:
    """Favorites, custom albums and hidden people of the library in data_folder."""

    def __init__(self, data_folder: Optional[Path] = None) -> None:
        self.set_data_folder(data_folder)

    def set_data_folder(self, data_folder: Optional[Path]) -> None:
        self._data_folder = data_folder
        self.load_warning: Optional[str] = None  # tell the user after opening, if set
        if data_folder is None:
            return
        try:
            self._import_json(data_folder / "collections.json")
        except Exception:  # nothing was imported or marked as such, so the next start tries again
            log.exception("Could not import collections.json")
            self.load_warning = (
                "Your favorites, albums and hidden people could not be read. "
                "Restart Auto-Sorter to try again."
            )

    @property
    def store_path(self) -> Optional[Path]:
        return self._data_folder / "library.db" if self._data_folder else None

    def _rows(self, sql: str, params: Iterable[Any] = ()) -> List[Any]:
        path = self.store_path
        if path is None or not path.is_file():  # opening it would create an empty library
            return []
        with Database(path) as db:
            return db._conn.execute(sql, tuple(params)).fetchall()

    @contextlib.contextmanager
    def _write(self) -> Iterator[Database]:
        if self.store_path is None:
            raise RuntimeError("No library is open")
        with Database(self.store_path) as db, db.transaction(immediate=True):
            yield db

    # ------------------------------------------------------------------
    # One-time import of collections.json
    # ------------------------------------------------------------------

    def _import_json(self, path: Path) -> None:
        if not path.is_file() or self._rows("SELECT 1 FROM meta WHERE key = ?", (_IMPORTED,)):
            return
        data = None
        for source in (path, path.with_suffix(".json.bak")):
            try:
                data = self._parse_json(source)
                break
            except FileNotFoundError:
                continue
            except OSError:
                raise  # in use by another program, for example: it may well be fine later
            except Exception:
                log.exception("%s is damaged", source)

        favorites, albums, hidden = data or ([], [], [])
        with self._write() as db:
            _add(db, _FAVORITES, favorites)
            for name, photos in albums:
                self._insert_album(db, name, photos)
            for info in hidden:
                self._insert_hidden(db, *info)
            db.set_meta(_IMPORTED, "1")

        if data is None:
            self.load_warning = (
                "Your favorites, albums and hidden people could not be read. "
                "The damaged file was kept in the data folder."
            )
        elif source != path:
            self.load_warning = (
                "Your favorites and albums file was damaged. The previous version was restored, "
                "so your last change may be missing."
            )

    @staticmethod
    def _parse_json(path: Path) -> Tuple[list, list, list]:
        """Read everything before anything is stored. Raises if the file is not as expected."""
        raw = json.loads(path.read_text(encoding="utf-8"))

        def photos(items: dict) -> List[dict]:
            return [{"path": i.get("path"), "sha256": i.get("sha256")} for i in items.values()]

        return (
            photos(raw.get("favorites", {})),
            [(str(a["name"]), photos(a.get("items", {}))) for a in raw.get("albums", {}).values()],
            [
                (int(p["person_id"]), str(p.get("display_name", "")), [int(f) for f in p.get("face_ids") or []])
                for p in raw.get("hidden_people", {}).values()
            ],
        )

    # ------------------------------------------------------------------
    # Finding the stored photos in the library
    # ------------------------------------------------------------------

    def _resolve(self, album_id: int, image_rows: Iterable[Any]) -> List[Any]:
        """The rows that are in the album, in the order they were added, without missing photos."""
        entries = self._rows(
            "SELECT id, path, sha256 FROM album_photos WHERE album_id = ? ORDER BY id", (album_id,)
        )
        if not entries:
            return []
        by_sha: Dict[str, Any] = {}
        by_path: Dict[str, Any] = {}
        for row in image_rows:
            if _row_get(row, "status", "processed") == "missing":
                continue
            path, sha = _identity(row)
            if sha:
                by_sha[sha] = row
            if path:
                by_path[path] = row

        found: Dict[Any, Any] = {}
        moved = []
        for entry in entries:
            row = by_sha.get(entry["sha256"])
            if row is None:
                row = by_path.get(entry["path"])
            elif _identity(row)[0] != entry["path"]:
                moved.append((_identity(row)[0], entry["id"]))
            if row is not None:
                found.setdefault(_row_get(row, "id", _row_get(row, "path")), row)
        if moved:
            # Remember the new place, so that the photo is still recognised if it is edited there
            try:
                with self._write() as db:
                    db._conn.executemany("UPDATE album_photos SET path = ? WHERE id = ?", moved)
            except Exception:
                log.warning("Could not store the new paths of moved photos", exc_info=True)
        return list(found.values())

    # ------------------------------------------------------------------
    # Favorites
    # ------------------------------------------------------------------

    def is_favorite(self, image_row: Any) -> bool:
        return self.all_favorites([image_row])

    def all_favorites(self, image_rows: Iterable[Any]) -> bool:
        entries = self._rows(
            "SELECT path, sha256 FROM album_photos WHERE album_id = ?", (_FAVORITES,)
        )
        paths, hashes = {e["path"] for e in entries} - {None}, {e["sha256"] for e in entries} - {None}
        return all(p in paths or sha in hashes for p, sha in map(_identity, image_rows))

    def set_favorite(self, image_row: Any, favorite: bool) -> bool:
        (self.add_favorites if favorite else self.remove_favorites)([image_row])
        return favorite

    def toggle_favorite(self, image_row: Any) -> bool:
        return self.set_favorite(image_row, not self.is_favorite(image_row))

    def add_favorites(self, image_rows: Iterable[Any]) -> int:
        with self._write() as db:
            return _add(db, _FAVORITES, image_rows)

    def remove_favorites(self, image_rows: Iterable[Any]) -> int:
        with self._write() as db:
            return _remove(db, _FAVORITES, image_rows)

    def favorite_count(self, image_rows: Optional[Iterable[Any]] = None) -> int:
        """Number of stored favorites, or of those that are in image_rows."""
        if image_rows is None:
            rows = self._rows("SELECT COUNT(*) FROM album_photos WHERE album_id = ?", (_FAVORITES,))
            return rows[0][0] if rows else 0
        return len(self.resolve_favorites(image_rows))

    def resolve_favorites(self, image_rows: Iterable[Any]) -> List[Any]:
        return self._resolve(_FAVORITES, image_rows)

    def favorite_keys_for_rows(self, image_rows: Iterable[Any]) -> Set[Any]:
        """Return set of row IDs (or paths) that are favorited for fast delegate lookup."""
        return {_row_get(r, "id", _row_get(r, "path")) for r in self.resolve_favorites(image_rows)}

    # ------------------------------------------------------------------
    # Custom albums. Their IDs are strings outside this class.
    # ------------------------------------------------------------------

    @staticmethod
    def _insert_album(
        db: Database, name: str, photos: Iterable[Any], album_id: Optional[int] = None
    ) -> str:
        new_id = db._conn.execute(
            "INSERT INTO albums (id, name) VALUES (?, ?)", (album_id, name.strip() or "New album")
        ).lastrowid
        _add(db, new_id, photos)
        return str(new_id)

    def list_albums(self) -> List[Dict[str, Any]]:
        rows = self._rows(
            "SELECT a.id, a.name, COUNT(p.id) AS count FROM albums a "
            "LEFT JOIN album_photos p ON p.album_id = a.id GROUP BY a.id ORDER BY a.id"
        )
        return [{"id": str(r["id"]), "name": r["name"], "count": r["count"]} for r in rows]

    def create_album(self, name: str, initial_rows: Iterable[Any] = ()) -> str:
        with self._write() as db:
            return self._insert_album(db, name, initial_rows)

    def rename_album(self, album_id: str, new_name: str) -> None:
        if new_name.strip():
            with self._write() as db:
                db._conn.execute(
                    "UPDATE albums SET name = ? WHERE id = ?", (new_name.strip(), int(album_id))
                )

    def delete_album(self, album_id: str) -> Optional[Dict[str, Any]]:
        """Delete an album. Returns what restore_album() needs to bring it back."""
        key = (int(album_id),)
        with self._write() as db:
            album = db._conn.execute("SELECT id, name FROM albums WHERE id = ?", key).fetchone()
            if album is None:
                return None
            photos = db._conn.execute(
                "SELECT path, sha256 FROM album_photos WHERE album_id = ? ORDER BY id", key
            ).fetchall()
            db._conn.execute("DELETE FROM album_photos WHERE album_id = ?", key)
            db._conn.execute("DELETE FROM albums WHERE id = ?", key)
        return {"id": album["id"], "name": album["name"], "photos": photos}

    def restore_album(self, album_data: Dict[str, Any]) -> None:
        with self._write() as db:
            self._insert_album(db, album_data["name"], album_data["photos"], album_data["id"])

    def add_to_album(self, album_id: str, image_rows: Iterable[Any]) -> int:
        key = int(album_id)
        with self._write() as db:
            if not db._conn.execute("SELECT 1 FROM albums WHERE id = ?", (key,)).fetchone():
                return 0
            return _add(db, key, image_rows)

    def remove_from_album(self, album_id: str, image_rows: Iterable[Any]) -> int:
        with self._write() as db:
            return _remove(db, int(album_id), image_rows)

    def resolve_album_photos(self, album_id: str, image_rows: Iterable[Any]) -> List[Any]:
        return self._resolve(int(album_id), image_rows)

    # ------------------------------------------------------------------
    # Hidden people
    # ------------------------------------------------------------------

    @staticmethod
    def _insert_hidden(db: Database, person_id: int, name: str, face_ids: Iterable[int]) -> None:
        db._conn.execute(
            "INSERT OR REPLACE INTO hidden_people (person_id, display_name, face_ids) VALUES (?, ?, ?)",
            (person_id, name, json.dumps(sorted(face_ids))),
        )

    def hide_person(
        self, person_id: int, display_name: str, face_ids: Optional[Iterable[int]] = None
    ) -> None:
        with self._write() as db:
            self._insert_hidden(db, person_id, display_name, face_ids or [])

    def unhide_person(self, person_id: int) -> None:
        with self._write() as db:
            db._conn.execute("DELETE FROM hidden_people WHERE person_id = ?", (person_id,))

    def list_hidden_people(self) -> List[Dict[str, Any]]:
        rows = self._rows("SELECT * FROM hidden_people ORDER BY rowid")
        return [{**dict(r), "face_ids": json.loads(r["face_ids"])} for r in rows]

    def is_person_hidden(self, person_id: int, person_face_ids: Optional[Set[int]] = None) -> bool:
        faces = {person_id: person_face_ids or set()}
        return self.filter_visible_persons([{"id": person_id}], faces)[1] == 1

    def filter_visible_persons(
        self, persons: Iterable[Any], face_ids_by_person: Optional[Dict[int, Set[int]]] = None
    ) -> Tuple[List[Any], int]:
        """Return (visible_persons, hidden_count)."""
        hidden = {h["person_id"]: h for h in self.list_hidden_people()}
        visible: List[Any] = []
        hidden_count = 0
        regrouped = []  # (old person ID, new one, name, faces)
        for person in persons:
            pid = person["id"]
            if pid not in hidden:
                faces = (face_ids_by_person or {}).get(pid) or set()
                old = next(
                    (
                        h for h in hidden.values()
                        if h["face_ids"]
                        and len(faces.intersection(h["face_ids"])) >= max(1, len(h["face_ids"]) // 2)
                    ),
                    None,
                )
                if old is None:
                    visible.append(person)
                    continue
                del hidden[old["person_id"]]
                hidden[pid] = {**old, "person_id": pid, "face_ids": list(faces)}
                regrouped.append((old["person_id"], pid, old["display_name"], faces))
            hidden_count += 1
        if regrouped:
            try:
                with self._write() as db:
                    for old_id, pid, name, faces in regrouped:
                        db._conn.execute("DELETE FROM hidden_people WHERE person_id = ?", (old_id,))
                        self._insert_hidden(db, pid, name, faces)
            except Exception:
                log.warning("Could not store the new IDs of hidden people", exc_info=True)
        return visible, hidden_count
