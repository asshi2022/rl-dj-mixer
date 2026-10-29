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
RB_HEADROOM = 0.5  # input peak fed to the rubberband CLI (its output is clamped to +-1)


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
        # The CLI clamps its output to [-1, 1] and, by default, restarts with reduced gain
        # when that clips -- decoded mp3s and summed stems often peak above 1, which cost
        # B's shifted tail ~3 dB. Feed it 6 dB of headroom and undo the scale afterwards.
        y = np.asarray(y, dtype=np.float32)
        peak = float(np.max(np.abs(y))) if y.size else 0.0
        g = RB_HEADROOM / peak if peak > RB_HEADROOM else 1.0
        sf.write(in_path, y * np.float32(g), sr, subtype="FLOAT")
        try:
            subprocess.run([exe, "-3", "--ignore-clipping", *args, in_path, out_path],
                           check=True, capture_output=True)
        except subprocess.CalledProcessError as e:
            err = (e.stderr or b"").decode("utf-8", "replace").strip()
            raise RuntimeError(f"rubberband {' '.join(args)} failed "
                               f"(exit {e.returncode}): {err or 'no stderr'}") from e
        out, _ = sf.read(out_path, dtype="float32", always_2d=y.ndim == 2)
        return out / np.float32(g) if g != 1.0 else out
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
