"""
Performance utilities for Auto-Sorter.

=== WHAT IS THIS FILE? (M8) ===
This module provides low-level performance controls:
1. Thread priority — set below-normal so worker threads yield to the UI thread
2. RSS monitoring — keep memory usage within a quarter of the installed memory
3. Worker count — calculate thread counts for the speed dial

=== WHY BELOW-NORMAL THREAD PRIORITY? ===
When running face detection on 20,000+ photos, worker threads can max out CPU
cores. Instead of lowering process-wide priority (which would slow down our own
UI thread), we lower the priority of the background worker threads.
Worker threads run at full speed when idle, but yield immediately to the UI
thread and other interactive applications.

=== WHY RSS MONITORING? ===
Each worker holds a whole decoded photo, so 16 workers can need several GB. Scans aim
to stay within a quarter of the installed memory: the number of workers is chosen to
fit, and if memory use still goes over it, fewer photos are processed at the same time.
"""

from enum import Enum
import logging
import os
import sys

log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════
# Speed Dial — worker count modes
# ══════════════════════════════════════════════════════════════════════

class SpeedMode(Enum):
    """Speed dial modes for the pipeline."""
    QUIET = "quiet"       # 1 worker — minimal CPU
    NORMAL = "normal"     # half the cores
    FAST = "fast"         # all cores


def get_cpu_count() -> int:
    """
    Get the number of available CPU cores.

    os.cpu_count() returns the number of LOGICAL cores (including
    hyperthreading). On a 4-core/8-thread CPU, this returns 8.
    We use logical cores because OpenCV releases the GIL and can
    benefit from hyperthreading for I/O-bound decode operations.

    Returns at least 1 even if os.cpu_count() returns None.
    """
    return os.cpu_count() or 1


def worker_count_for_mode(mode: SpeedMode) -> int:
    """
    Calculate the number of detection workers for a given speed mode.

    Args:
        mode: The user's selected speed dial setting.

    Returns:
        Number of worker threads to use.

    Examples (on an 8-core machine with 16 GB of memory):
        QUIET  → 1 worker
        NORMAL → 4 workers (8 // 2)
        FAST   → 8 workers
    With 4 GB of memory at most 3 workers are used, whatever the number of cores.
    """
    if mode == SpeedMode.QUIET:
        return 1
    cpus = get_cpu_count()
    wanted = cpus if mode == SpeedMode.FAST else cpus // 2
    return max(1, min(wanted, memory_limit() // _BYTES_PER_WORKER))


# ══════════════════════════════════════════════════════════════════════
# Thread Priority (per-thread)
# ══════════════════════════════════════════════════════════════════════

def opencv_threads_for_mode(mode: SpeedMode) -> int:
    """
    Value for cv2.setNumThreads(): how many threads OpenCV may use inside each worker.

    OpenCV splits a single detection over every core on its own, so limiting the number of
    workers alone does not keep Quiet mode quiet. -1 is OpenCV's default (all cores).
    """
    return 1 if mode == SpeedMode.QUIET else -1


def set_current_thread_below_normal() -> bool:
    """Lower the priority of the CALLING thread only (Windows). No-op elsewhere.

    Used as the ThreadPoolExecutor initializer so decoding/detection threads yield
    to the UI thread, which keeps normal priority.
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.GetCurrentThread.restype = ctypes.c_void_p
        kernel32.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        THREAD_PRIORITY_BELOW_NORMAL = -1
        return bool(kernel32.SetThreadPriority(kernel32.GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL))
    except (OSError, AttributeError):
        return False


# Rough memory use of one worker while it detects faces in a 24-megapixel photo
_BYTES_PER_WORKER = 300 * 1024 * 1024


def get_total_ram_bytes() -> int:
    """Installed memory in bytes, or 0 if unknown."""
    if sys.platform != "win32":
        try:
            return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (OSError, ValueError):
            return 0
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong)
            for name in (
                "ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual",
            )
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
        return 0
    return int(status.ullTotalPhys)


def memory_limit() -> int:
    """How much memory a scan should use at most: a quarter of what the PC has."""
    return (get_total_ram_bytes() or 4 * 1024 ** 3) // 4


def get_rss_bytes() -> int:
    """
    Get the current Resident Set Size (physical memory used) in bytes.

    On Windows, uses GetProcessMemoryInfo via ctypes.
    On other platforms, tries /proc/self/status (Linux) or resource module.

    Returns 0 if memory info is unavailable (never blocks or crashes).
    """
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
            psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD]
            handle = kernel32.GetCurrentProcess()

            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return int(pmc.WorkingSetSize)
            return 0

        else:
            # Linux: read from /proc/self/status
            try:
                with open("/proc/self/status") as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            # Format: "VmRSS:    12345 kB"
                            return int(line.split()[1]) * 1024
            except FileNotFoundError:
                pass

            # Fallback: resource module (macOS, BSD)
            import resource
            # ru_maxrss is in bytes on macOS, KB on Linux
            usage = resource.getrusage(resource.RUSAGE_SELF)
            if sys.platform == "darwin":
                return usage.ru_maxrss  # bytes on macOS
            return usage.ru_maxrss * 1024  # KB on Linux

    except Exception:
        log.warning("Failed to determine process RSS memory", exc_info=True)
        return 0


def is_memory_pressure() -> bool:
    """True if the app uses more than memory_limit(), so fewer photos should be processed at once."""
    return get_rss_bytes() > memory_limit()  # 0 = can't measure -> assume OK
