from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import audio_ops as ops
from .recipe import BEATS_PER_BAR, LANES, Recipe


@dataclass
class RenderResult:
    mix: np.ndarray
    a_lanes: dict
    b_lanes: dict
    sr: int


def _target_bpm(recipe: Recipe, bpm_a: float, bpm_b: float) -> float:
    if recipe.tempo_plan == "A":
        return bpm_a
    if recipe.tempo_plan == "B":
        return bpm_b
    return (bpm_a + bpm_b) / 2.0


def render(recipe, a_lanes, b_lanes, bpm_a, bpm_b, sr) -> RenderResult:
    target = _target_bpm(recipe, bpm_a, bpm_b)
    bar_sec = 60.0 / target * BEATS_PER_BAR
    window_n = int(recipe.length_bars * bar_sec * sr)
    offset_n = int(recipe.phase_offset * bar_sec * sr)

    a_out, b_out = {}, {}
    for lane in LANES:
        sa = recipe.a_lanes[lane]
        ya = ops.time_stretch(a_lanes[lane], target / bpm_a)
        ya = ops.fit_length(ya, window_n)
        ya = ops.three_band_eq(ya, sr, sa.eq_low, sa.eq_mid, sa.eq_high)
        ya = ya * ops.fade_curve(window_n, sa.fade_start, sa.fade_end, "out")
        a_out[lane] = ya.astype(np.float32)

        sb = recipe.b_lanes[lane]
        yb = ops.time_stretch(b_lanes[lane], target / bpm_b)
        yb = np.pad(yb, (offset_n, 0)).astype(np.float32)
        yb = ops.fit_length(yb, window_n)
        yb = ops.three_band_eq(yb, sr, sb.eq_low, sb.eq_mid, sb.eq_high)
        yb = yb * ops.fade_curve(window_n, sb.fade_start, sb.fade_end, "in")
        b_out[lane] = yb.astype(np.float32)

    raw_mix = sum(a_out.values()) + sum(b_out.values())
    peak = float(np.max(np.abs(raw_mix))) + 1e-9
    scale = 0.98 / peak if peak > 0.98 else 1.0
    if scale != 1.0:
        a_out = {lane: (y * scale).astype(np.float32) for lane, y in a_out.items()}
        b_out = {lane: (y * scale).astype(np.float32) for lane, y in b_out.items()}
    mix = (raw_mix * scale).astype(np.float32)
    return RenderResult(mix=mix, a_lanes=a_out, b_lanes=b_out, sr=sr)
