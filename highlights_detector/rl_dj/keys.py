"""Key detection (Krumhansl-Kessler) and Camelot wheel helpers."""
from __future__ import annotations

import librosa
import numpy as np

_KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def detect_key(y: np.ndarray, sr: int) -> tuple[int, str]:
    """Return (tonic pitch class with C=0, "major"|"minor")."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    best, best_r = (0, "major"), -np.inf
    for mode, prof in (("major", _KK_MAJOR), ("minor", _KK_MINOR)):
        for pc in range(12):
            r = np.corrcoef(chroma, np.roll(prof, pc))[0, 1]
            if np.isfinite(r) and r > best_r:
                best, best_r = (pc, mode), r
    return best


def camelot(tonic_pc: int, mode: str) -> str:
    """Standard Camelot code, e.g. C major -> 8B, A minor -> 8A."""
    major_pc = (tonic_pc + 3) % 12 if mode == "minor" else tonic_pc % 12
    number = (7 * major_pc + 7) % 12 + 1
    return f"{number}{'A' if mode == 'minor' else 'B'}"


def _split(code: str) -> tuple[int, str]:
    return int(code[:-1]), code[-1].upper()


def shift_camelot(code: str, semitones: int) -> str:
    """Each semitone up adds 7 to the wheel number (mod 12, 1..12)."""
    n, letter = _split(code)
    return f"{(n - 1 + 7 * semitones) % 12 + 1}{letter}"


def camelot_distance(a: str, b: str) -> int:
    na, la = _split(a)
    nb, lb = _split(b)
    d = abs(na - nb)
    d = min(d, 12 - d)
    if la == lb:
        return d
    return 1 if d == 0 else d + 1


def camelot_score(distance: int) -> float:
    return {0: 1.0, 1: 0.8, 2: 0.4}.get(distance, 0.0)
