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


def _bpm_from_beats(beats: np.ndarray) -> float:
    if len(beats) < 2:
        return 0.0
    return float(60.0 / np.median(np.diff(beats)))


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
