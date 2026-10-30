"""Beat/downbeat grid: beat_this (GPU) with a librosa fallback, plus tempo folding."""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

MAX_STRETCH = 0.08
_ANALYSIS_SR = 22050
_MODEL = None
_HOP = 128  # fine frame grid so BPM is not quantised by 23 ms frames


@dataclass(frozen=True)
class BeatGrid:
    beats: np.ndarray
    downbeats: np.ndarray
    bpm: float
    backend: str = "librosa"


REGULAR_TOL = 0.12  # an IBI within +-12 % of the median one is "regular"
MIN_REGULAR_IBIS = 8  # fewer regular IBIs than this: no precise tempo
_EDGE_S = 0.05  # time limits are widened by this (a frame-quantised beat on the limit)


def precise_ibi(beats, lo: float | None = None, hi: float | None = None) -> float | None:
    """Seconds per beat, free of the tracker's frame quantisation.

    beat_this reports beats on 20 ms frames, so ``median(IBI)`` snaps the tempo to a
    multiple of 20 ms (~1.4 % off at 86 BPM). Instead: take the beats within [lo, hi]
    (widened by ``_EDGE_S``), keep the IBIs within ``REGULAR_TOL`` of their median, and
    return the least-squares slope of beat time vs. beat index over the runs of
    consecutive regular IBIs (one common slope, one intercept per run, so a missed or extra
    beat between runs does not bias it). ``None`` with fewer than ``MIN_REGULAR_IBIS``.
    """
    t = np.asarray(beats, dtype=float)
    if lo is not None:
        t = t[t >= lo - _EDGE_S]
    if hi is not None:
        t = t[t <= hi + _EDGE_S]
    if len(t) < 2:
        return None
    d = np.diff(t)
    coarse = float(np.median(d))
    if coarse <= 0:
        return None
    ok = np.abs(d / coarse - 1.0) <= REGULAR_TOL
    if int(ok.sum()) < MIN_REGULAR_IBIS:
        return None
    num = den = 0.0
    edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
    for i, j in zip(edges[::2], edges[1::2]):  # regular IBIs i..j-1 -> beats i..j
        seg = t[i:j + 1]
        k = np.arange(len(seg)) - (len(seg) - 1) / 2.0
        num += float(k @ (seg - seg.mean()))
        den += float(k @ k)
    return num / den


ANCHOR_MIN_RUN = 4  # beats in the anchor's regular run needed to refine its time
ANCHOR_MAX_SHIFT_S = 0.035  # a refinement larger than this is not a quantisation error


def fit_beat(beats, anchor: float, ibi: float, lo: float | None = None,
             hi: float | None = None) -> float:
    """Time of the beat at ``anchor`` on the local beat line instead of its frame-quantised
    tracker time: the line of slope ``ibi`` through the run of regular beats (IBI within
    ``REGULAR_TOL`` of ``ibi``) within [lo, hi] that contains the anchor's nearest beat,
    intercept by least squares (the mean residual of that run). Returns ``anchor``
    unchanged when that run has fewer than ``ANCHOR_MIN_RUN`` beats or the refinement
    exceeds ``ANCHOR_MAX_SHIFT_S``.
    """
    t = np.asarray(beats, dtype=float)
    if lo is not None:
        t = t[t >= lo - _EDGE_S]
    if hi is not None:
        t = t[t <= hi + _EDGE_S]
    if len(t) < ANCHOR_MIN_RUN or ibi <= 0:
        return float(anchor)
    k = int(np.argmin(np.abs(t - anchor)))
    ok = np.abs(np.diff(t) / ibi - 1.0) <= REGULAR_TOL
    i, j = k, k
    while i > 0 and ok[i - 1]:
        i -= 1
    while j < len(ok) and ok[j]:
        j += 1
    if j - i + 1 < ANCHOR_MIN_RUN:
        return float(anchor)
    fitted = float(np.mean(t[i:j + 1] - (np.arange(i, j + 1) - k) * ibi))
    return fitted if abs(fitted - anchor) <= ANCHOR_MAX_SHIFT_S else float(anchor)


def _bpm_from_beats(beats: np.ndarray) -> float:
    if len(beats) < 2:
        return 0.0
    ibi = precise_ibi(beats)
    if ibi is None:  # too few regular beats: the plain median
        ibi = float(np.median(np.diff(beats)))
    return float(60.0 / ibi)


def _beat_this(audio_path: str) -> BeatGrid:
    global _MODEL
    if _MODEL is None:
        import torch
        from beat_this.inference import File2Beats

        _MODEL = File2Beats(
            checkpoint_path="final0",
            device="cuda" if torch.cuda.is_available() else "cpu",
            dbn=False,
        )
    beats, downbeats = _MODEL(audio_path)
    beats = np.asarray(beats, dtype=float)
    downbeats = np.asarray(downbeats, dtype=float)
    if len(beats) < 2:
        raise RuntimeError("beat_this found no beats")
    return BeatGrid(beats, downbeats, _bpm_from_beats(beats), "beat_this")


def _librosa_grid(y, sr, low_y) -> BeatGrid:
    import librosa

    _, frames = librosa.beat.beat_track(y=y, sr=sr, hop_length=_HOP)
    beats = librosa.frames_to_time(frames, sr=sr, hop_length=_HOP)
    beats = np.asarray(beats, dtype=float)
    if len(beats) < 2:
        raise ValueError("too few beats detected")
    env = librosa.onset.onset_strength(y=y if low_y is None else low_y, sr=sr, hop_length=_HOP)
    env_t = librosa.frames_to_time(np.arange(len(env)), sr=sr, hop_length=_HOP)
    vals = np.interp(beats, env_t, env)
    best, best_score = 0, -np.inf
    for p in range(4):
        sel = vals[p::4]
        score = float(sel.mean()) if len(sel) else -np.inf
        if score > best_score:
            best, best_score = p, score
    return BeatGrid(beats, beats[best::4].copy(), _bpm_from_beats(beats), "librosa")


def detect_grid(audio_path, backend="auto", y=None, sr=None, low_y=None) -> BeatGrid:
    if backend == "auto":
        try:
            return _beat_this(audio_path)
        except Exception as error:
            warnings.warn(f"beat_this failed, falling back to librosa: {error!r}")
            backend = "librosa"
    if backend != "librosa":
        raise ValueError(f"unknown backend {backend!r}")
    if y is not None and sr is None:
        raise ValueError("sr is required when y is given")
    if y is None:
        import librosa

        y, sr = librosa.load(audio_path, sr=_ANALYSIS_SR, mono=True)
    return _librosa_grid(y, sr, low_y)


def fold_tempo(bpm_a: float, bpm_b: float) -> tuple[float, float]:
    m = min((1.0, 0.5, 2.0), key=lambda k: abs(bpm_a * k / bpm_b - 1))
    return m, bpm_b / (bpm_a * m)


def beatmatchable(ratio: float) -> bool:
    return bool(abs(ratio - 1) <= MAX_STRETCH)
