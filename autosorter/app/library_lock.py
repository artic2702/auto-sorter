"""Makes sure that only one running Auto-Sorter uses a library at a time."""

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QLockFile

# The library this process has open. Not per window: the lock is about other processes.
_lock: Optional[QLockFile] = None


def lock_library(data_folder: Path) -> bool:
    """
    Reserve the library in data_folder, giving up the one reserved before.

    Returns False, keeping the previous library, if another Auto-Sorter has it open. Two of them
    would overwrite each other's albums and regroup people at the same time.

    Qt removes a lock left behind by a crash by itself: on Windows the file cannot be deleted
    while the program that created it is still running, on this computer or on another one.
    """
    global _lock
    file_name = str(data_folder / "autosorter.lock")
    if _lock is not None and _lock.fileName() == file_name:
        return True
    lock = QLockFile(file_name)
    if not lock.tryLock(0) and lock.error() == QLockFile.LockError.LockFailedError:
        return False
    unlock_library()
    _lock = lock
    return True


def unlock_library() -> None:
    global _lock
    if _lock is not None:
        _lock.unlock()
        _lock = None
