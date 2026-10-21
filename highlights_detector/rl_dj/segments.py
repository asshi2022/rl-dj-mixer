from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np

from highlights_detector.separator import DemucsSeparator
from .recipe import LANES


def slice_segment(y: np.ndarray, center_s: float, pre_s: float, post_s: float, sr: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    start = int((center_s - pre_s) * sr)
    end = int((center_s + post_s) * sr)
    n = end - start
    out = np.zeros(n, dtype=np.float32)
    src_start = max(start, 0)
    src_end = min(end, len(y))
    if src_end > src_start:
        out[src_start - start: src_end - start] = y[src_start:src_end]
    return out


def build_lane_segments(track_path, cue_times, sr, pre_s=1.0, post_s=8.0):
    separator = DemucsSeparator()
    vocals_path, _drums_path = separator.separate(track_path)
    stem_dir = Path(vocals_path).parent  # holds vocals.wav / drums.wav / bass.wav / other.wav
    lanes_full = {}
    bpm = 120.0
    for lane in LANES:
        y, _ = librosa.load(str(stem_dir / f"{lane}.wav"), sr=sr, mono=True)
        lanes_full[lane] = y.astype(np.float32)
        if lane == "drums":
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            tempo_val = float(np.asarray(tempo).reshape(-1)[0]) if np.asarray(tempo).size else 0.0
            bpm = tempo_val if tempo_val > 0 else 120.0
    per_cue = []
    for t in cue_times:
        per_cue.append({lane: slice_segment(lanes_full[lane], t, pre_s, post_s, sr) for lane in LANES})
    return per_cue, bpm
