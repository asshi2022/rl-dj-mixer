"""Rubber Band CLI wrappers: pitch shift and exact-length time stretch."""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from highlights_detector.rl_dj.audio_ops import time_stretch

PROJECT_ROOT = Path(__file__).parents[2]


def find_rubberband() -> str | None:
    env = os.environ.get("RUBBERBAND_PATH")
    if env and Path(env).is_file():
        return env
    for p in sorted((PROJECT_ROOT / "tools" / "rubberband").glob("**/rubberband.exe")):
        return str(p)
    return shutil.which("rubberband")


def pitch_available() -> bool:
    return find_rubberband() is not None


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if len(y) >= n:
        return y[:n]
    pad = [(0, n - len(y))] + [(0, 0)] * (y.ndim - 1)
    return np.pad(y, pad).astype(np.float32)


def _run_cli(y: np.ndarray, sr: int, args: list[str]) -> np.ndarray:
    exe = find_rubberband()
    if exe is None:
        raise RuntimeError("rubberband binary not found (run scripts/install_rubberband.py)")
    fd_in, in_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd_in)
    fd_out, out_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd_out)
    try:
        sf.write(in_path, np.asarray(y, dtype=np.float32), sr, subtype="FLOAT")
        subprocess.run([exe, "-3", *args, in_path, out_path],
                       check=True, capture_output=True)
        out, _ = sf.read(out_path, dtype="float32", always_2d=y.ndim == 2)
        return out
    finally:
        for p in (in_path, out_path):
            try:
                os.remove(p)
            except OSError:
                pass


def pitch_shift(y: np.ndarray, sr: int, semitones: int) -> np.ndarray:
    if semitones == 0:
        return y
    y = np.asarray(y, dtype=np.float32)
    out = _run_cli(y, sr, ["-p", str(semitones)])
    return _fit(out, len(y))


def stretch_to_length(y: np.ndarray, sr: int, n_out: int, quality: str) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if quality == "final" and pitch_available():
        out = _run_cli(y, sr, ["-D", f"{n_out / sr:.6f}"])
    else:
        rate = len(y) / n_out
        if y.ndim == 2:
            out = np.stack([time_stretch(y[:, c], rate) for c in range(y.shape[1])], axis=1)
        else:
            out = time_stretch(y, rate)
    return _fit(out, n_out)
