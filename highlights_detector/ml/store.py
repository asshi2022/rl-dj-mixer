"""Prepared tracks: analysis plus only the stem audio a transition can use.

A track is mixed out of near its end (as A) and into near its start (as B), so the full stems
(~150 MB) are reduced to a tail and a head (mono, SEARCH_SR, int16), the head also
pitch-shifted by -1 and +1 semitone. ``Region`` lets the renderer read them as if they were
the full-length lanes.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from ..rl_dj.beatgrid import beatmatchable, fold_tempo
from ..rl_dj.recipe import BEATS_PER_BAR, KEY_SHIFTS, LANES
from ..rl_dj.render import POST_ROLL_BARS, PairContext
from ..rl_dj.track_analysis import PROJECT_ROOT, SEARCH_SR, TrackAnalysis

ML_ROOT = PROJECT_ROOT / "data" / "ml"
MARGIN_S = 1.0  # extra audio around the earliest exit / after the last post-roll
INT16 = 32767.0


class Region:
    """Samples [offset, offset + len(data)) of a lane that is ``total`` samples long.
    Reading outside the stored part is an error, never silence."""

    def __init__(self, data: np.ndarray, scale: float, offset: int, total: int):
        self.data, self.scale, self.offset, self.total = data, scale, offset, total

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, key: slice) -> np.ndarray:
        start, stop, step = key.indices(self.total)
        if step != 1:
            raise IndexError("only contiguous slices")
        if stop <= start:
            return np.zeros(0, np.float32)
        lo, hi = start - self.offset, stop - self.offset
        if lo < 0 or hi > len(self.data):
            raise IndexError(f"samples [{start}, {stop}) are not stored")
        return self.data[lo:hi].astype(np.float32) * np.float32(self.scale / INT16)


def head_end_s(t: TrackAnalysis) -> float:
    last = max(float(t.downbeats[e.bar]) for e in t.entries)
    post = (POST_ROLL_BARS + 0.5) * BEATS_PER_BAR * 60.0 / t.bpm
    return min(t.duration, last + post + MARGIN_S)


def tail_start_s(t: TrackAnalysis) -> float:
    return max(0.0, min(float(t.downbeats[e.bar]) for e in t.exits) - MARGIN_S)


def _quantise(lanes: list[np.ndarray]) -> tuple[np.ndarray, float]:
    y = np.stack(lanes)
    scale = max(1.0, float(np.abs(y).max(initial=0.0)))
    return np.round(y / scale * INT16).astype(np.int16), scale


def head_length(t: TrackAnalysis, lanes: dict) -> int:
    return min(len(lanes[LANES[0]]), int(round(head_end_s(t) * SEARCH_SR)))


def save_track(folder: Path, analysis: TrackAnalysis, lanes: dict, heads: dict) -> None:
    """``lanes``: full-length mono lanes at SEARCH_SR; ``heads``: key shift -> lanes of the
    first ``head_length`` samples. track.json is written last: a folder without it is
    unfinished."""
    folder.mkdir(parents=True, exist_ok=True)
    tail_0 = int(round(tail_start_s(analysis) * SEARCH_SR))
    tail, tail_scale = _quantise([lanes[lane][tail_0:] for lane in LANES])
    np.save(folder / "tail.npy", tail)
    packed = [_quantise([heads[s][lane] for lane in LANES]) for s in KEY_SHIFTS]
    np.save(folder / "head.npy", np.stack([y for y, _ in packed]))
    meta = {"total": len(lanes[LANES[0]]), "tail_start": tail_0, "tail_scale": tail_scale,
            "head_scales": [scale for _, scale in packed], "analysis": analysis.to_json()}
    tmp = folder / "track.json.tmp"
    tmp.write_text(json.dumps(meta), encoding="utf-8")
    os.replace(tmp, folder / "track.json")


class StoredTrack:
    def __init__(self, folder: Path):
        meta = json.loads((Path(folder) / "track.json").read_text(encoding="utf-8"))
        self.analysis = TrackAnalysis.from_json(meta["analysis"])
        tail = np.load(Path(folder) / "tail.npy", mmap_mode="r")
        head = np.load(Path(folder) / "head.npy", mmap_mode="r")
        total = meta["total"]
        self.tail = {lane: Region(tail[k], meta["tail_scale"], meta["tail_start"], total)
                     for k, lane in enumerate(LANES)}
        self.heads = {s: {lane: Region(head[i, k], meta["head_scales"][i], 0, total)
                          for k, lane in enumerate(LANES)}
                      for i, s in enumerate(KEY_SHIFTS)}


def pair_context(a: StoredTrack, b: StoredTrack) -> PairContext:
    m, ratio = fold_tempo(a.analysis.bpm, b.analysis.bpm)
    return PairContext(a=a.analysis, b=b.analysis, sr=SEARCH_SR, m=float(m), ratio=float(ratio),
                       beatmatched=beatmatchable(ratio), a_lanes=a.tail, b_lanes=b.heads[0],
                       b_shifted={s: h for s, h in b.heads.items() if s != 0})
