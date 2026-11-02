"""Give memory back when the computer runs short of it, and wait until there is enough."""
from __future__ import annotations

import ctypes
import sys
import time

LOW_GB = 1.0  # below this the work steps aside
ENOUGH_GB = 4.0  # and comes back above this
CHECK_S = 30


class LowMemory(Exception):
    """The process should end and free its memory; ``night`` starts it again later."""


class _Status(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                *((name, ctypes.c_ulonglong) for name in (
                    "total", "free", "total_commit", "free_commit", "total_virtual",
                    "free_virtual", "free_extended"))]


def free_gb() -> float:
    """Memory that programs can still take: the smaller of free RAM and free commit."""
    if sys.platform != "win32":
        return float("inf")
    status = _Status(length=ctypes.sizeof(_Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return min(status.free, status.free_commit) / 2 ** 30


def is_low() -> bool:
    return free_gb() < LOW_GB


def wait_for_memory(log=print, enough: float = ENOUGH_GB) -> None:
    if free_gb() >= enough:
        return
    log(f"memory: {free_gb():.1f} GB free, waiting for {enough:.0f} GB")
    while free_gb() < enough:
        time.sleep(CHECK_S)
    log("memory: enough again")
