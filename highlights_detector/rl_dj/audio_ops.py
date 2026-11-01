from __future__ import annotations

from functools import lru_cache

import librosa
import numpy as np
from scipy.signal import butter, sosfilt


def time_stretch(y: np.ndarray, rate: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if rate == 1.0 or len(y) == 0:  # callers decide when a tiny rate change is worth it
        return y
    return librosa.effects.time_stretch(y, rate=rate).astype(np.float32)


@lru_cache(maxsize=64)
def _design(sr, btype, cutoff):
    return butter(4, cutoff, btype=btype, fs=sr, output="sos")


def _filter(y, sr, btype, cutoff):
    # time is axis 0: mono (n,) and stereo (n, ch)
    return sosfilt(_design(sr, btype, cutoff), y, axis=0)


def eq_bands(y, sr, low_cross=200.0, high_cross=4000.0):
    """(low, mid, high) bands of y: the slow part of the EQ, independent of its gains."""
    y = np.asarray(y, dtype=np.float32)
    return (_filter(y, sr, "low", low_cross).astype(np.float32),
            _filter(y, sr, "band", (low_cross, high_cross)).astype(np.float32),
            _filter(y, sr, "high", high_cross).astype(np.float32))


def mix_bands(bands, low_db, mid_db, high_db):
    g = [np.float32(10.0 ** (db / 20.0)) for db in (low_db, mid_db, high_db)]
    return g[0] * bands[0] + g[1] * bands[1] + g[2] * bands[2]


def three_band_eq(y, sr, low_db, mid_db, high_db, low_cross=200.0, high_cross=4000.0):
    # Note: overlapping order-4 Butterworth bands do not perfectly reconstruct the input;
    # mild ripple at 200 Hz / 4000 Hz crossovers is expected and self-consistent for optimization.
    return mix_bands(eq_bands(y, sr, low_cross, high_cross), low_db, mid_db, high_db)


def fade_curve(n: int, start_frac: float, end_frac: float, direction: str) -> np.ndarray:
    env = np.zeros(n, dtype=np.float32)
    s = min(int(np.clip(start_frac, 0.0, 1.0) * n), n - 1)
    e = int(np.clip(end_frac, 0.0, 1.0) * n)
    if e <= s:
        e = min(n, s + 1)
    last = min(e, n - 1)  # ramp endpoints inclusive: env[last] is exactly 1.0 / 0.0
    ramp = np.linspace(0.0, 1.0, last - s + 1, dtype=np.float32)
    if direction == "in":
        env[s:last + 1] = ramp
        env[last + 1:] = 1.0
    else:  # "out"
        env[:s] = 1.0
        env[s:last + 1] = 1.0 - ramp
    return env


def fit_length(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if len(y) >= n:
        return y[:n]
    return np.pad(y, (0, n - len(y))).astype(np.float32)


def peak_normalize(y: np.ndarray, peak: float = 0.98) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    m = float(np.max(np.abs(y))) + 1e-9
    if m > peak:
        return (y * (peak / m)).astype(np.float32)
    return y
