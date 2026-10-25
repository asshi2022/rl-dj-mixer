from __future__ import annotations

import librosa
import numpy as np
from scipy.signal import butter, sosfilt


def time_stretch(y: np.ndarray, rate: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if rate == 1.0 or len(y) == 0:  # callers decide when a tiny rate change is worth it
        return y
    return librosa.effects.time_stretch(y, rate=rate).astype(np.float32)


def _filter(y, sr, btype, cutoff):
    sos = butter(4, cutoff, btype=btype, fs=sr, output="sos")
    return sosfilt(sos, y, axis=0)  # time is axis 0: mono (n,) and stereo (n, ch)


def three_band_eq(y, sr, low_db, mid_db, high_db, low_cross=200.0, high_cross=4000.0):
    y = np.asarray(y, dtype=np.float32)
    low = _filter(y, sr, "low", low_cross)
    high = _filter(y, sr, "high", high_cross)
    mid = _filter(y, sr, "band", [low_cross, high_cross])
    g = lambda db: 10.0 ** (db / 20.0)
    out = g(low_db) * low + g(mid_db) * mid + g(high_db) * high
    # Note: overlapping order-4 Butterworth bands do not perfectly reconstruct the input;
    # mild ripple at 200 Hz / 4000 Hz crossovers is expected and self-consistent for optimization.
    return out.astype(np.float32)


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
