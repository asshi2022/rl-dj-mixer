"""Pair context and transition-window render (spec 2.2, 2.6, 2.7).

The window is B's lead-in: the ``L`` bars of B right before the drop (landing), with A's
tail laid over it. A starts on the downbeat of the chosen exit; when the tempos are
beat-matchable it is time-stretched so its beats fall on B's grid, otherwise (fallback) it
plays unstretched over a 4-bar window while its drums and bass leave by mid-window.
B always plays natively (pitch-shifted when ``key_shift != 0``), so the drop lands at
sample ``window_n`` with no tempo jump. Two bars of plain B follow as post-roll.

All spans are tempo-derived (constant tempo per track, spec 2.3): only B's landing downbeat
and A's exit downbeat come from the beat tracker. The window is ``L`` bars at B's tempo
before the landing and A's source is the same ``L`` bars at A's (folded) tempo from the
exit, so the stretch applied to A is exactly ``ctx.ratio`` -- a missed downbeat or a
half-rate intro in the tracker output cannot turn it into a 0.25x-2x stretch.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from . import audio_ops as ops
from .beatgrid import beatmatchable, fold_tempo
from .pitch import pitch_available, pitch_shift, stretch_to_length
from .recipe import BEATS_PER_BAR, FADE_STEPS, LANES, LENGTH_CHOICES, LaneSetting, Recipe
from .track_analysis import SEARCH_SR, TrackAnalysis, load_lanes

POST_ROLL_BARS = 2
FALLBACK_BARS = 4
FALLBACK_LOW_LANES = ("drums", "bass")
FALLBACK_LOW_END = 0.5  # A's drums/bass are gone by mid-window on the fallback path
# A's vocal is gone within the first bar when the stretch exceeds this (instruments still stretch)
VOCAL_STRETCH_LIMIT = 0.03
# LRU size per cache. Task 9's search samples only the top 4 (exit, entry) pairs:
# <= 12 A keys (4 exits x 3 L) and <= 27 B keys (3 entries x 3 L x 3 shifts).
CACHE_MAX = 32
SAME_LENGTH_S = 0.002  # skip the stretch only when A's span is within 2 ms of the window


@dataclass
class RenderResult:
    mix: np.ndarray
    a_lanes: dict
    b_lanes: dict
    sr: int
    window_n: int | None = None  # transition samples; the landing (B's drop) is at window_n
    post_n: int = 0  # B post-roll samples after the landing
    bar_n: float = 0.0  # samples per bar of B
    length_bars: int = 0  # effective L after clipping
    beatmatched: bool = True
    a_start_s: float = 0.0  # where A's tail starts in A (sample-exact at sr)
    b_start_s: float = 0.0  # where B's lead-in starts in B
    b_landing_s: float = 0.0  # B's drop, in B

    def __post_init__(self):
        if self.window_n is None:
            self.window_n = len(self.mix) - self.post_n


@dataclass(eq=False)
class PairContext:
    a: TrackAnalysis
    b: TrackAnalysis
    sr: int
    m: float  # tempo fold: a.bpm * m ~ b.bpm
    ratio: float  # b.bpm / (a.bpm * m)
    beatmatched: bool
    a_lanes: dict | None  # full-length lanes at sr (search mode); None -> load spans on demand
    b_lanes: dict | None
    quality: str = "search"
    mono: bool = True
    # (exit_choice, L, window_n) -> (lanes, start sample): window_n follows B's grid, so two
    # entries with the same L can need different stretch targets
    a_cache: OrderedDict = field(default_factory=OrderedDict, repr=False)
    b_cache: OrderedDict = field(default_factory=OrderedDict, repr=False)  # (entry, L, shift)

    @classmethod
    def build(cls, a: TrackAnalysis, b: TrackAnalysis, sr: int = SEARCH_SR, mono: bool = True,
              quality: str = "search") -> "PairContext":
        m, ratio = fold_tempo(a.bpm, b.bpm)
        full = quality == "search"  # search: load each track once and slice
        return cls(
            a=a, b=b, sr=int(sr), m=float(m), ratio=float(ratio),
            beatmatched=beatmatchable(ratio),
            a_lanes=load_lanes(a, sr, mono) if full else None,
            b_lanes=load_lanes(b, sr, mono) if full else None,
            quality=quality, mono=mono,
        )


def effective_length(length_bars: int, bars_before_landing: int, bars_after_exit: int) -> int:
    """Largest LENGTH_CHOICES value that fits the recipe, B's lead-in and A's tail (min 4)."""
    fits = [c for c in LENGTH_CHOICES
            if c <= length_bars and c <= bars_before_landing and c <= bars_after_exit]
    return max(fits) if fits else LENGTH_CHOICES[0]


def bar_seconds(t: TrackAnalysis) -> float:
    """One bar at the track's tempo (4/4, constant tempo)."""
    return BEATS_PER_BAR * 60.0 / t.bpm


def _window_bars(recipe: Recipe, a: TrackAnalysis, b: TrackAnalysis, m: float,
                 beatmatched: bool) -> int:
    """Effective L. B's lead-in is measured in time at B's tempo (the window must not start
    before B's beginning); A's tail stays in A's own bars (A needs L / m of them)."""
    if not beatmatched:
        return FALLBACK_BARS
    i = a.exits[recipe.exit_choice].bar
    landing_s = float(b.downbeats[b.entries[recipe.entry_choice].bar])
    before = math.floor(landing_s / bar_seconds(b) + 1e-6)
    return effective_length(recipe.length_bars, before, math.floor((a.n_bars - i) * m))


def window_length(recipe: Recipe, a: TrackAnalysis, b: TrackAnalysis) -> int:
    """The effective L that ``render_window`` uses for this recipe and pair."""
    m, ratio = fold_tempo(a.bpm, b.bpm)
    return _window_bars(recipe, a, b, m, beatmatchable(ratio))


# --------------------------------------------------------------------------- helpers


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    """Crop or zero-pad along time (axis 0) to exactly n samples, float32."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) >= n:
        return y[:n]
    return np.pad(y, [(0, n - len(y))] + [(0, 0)] * (y.ndim - 1))


def _col(w: np.ndarray, y: np.ndarray) -> np.ndarray:
    return w[:, None] if y.ndim == 2 else w


def _get(cache: OrderedDict, key):
    """LRU lookup: a hit becomes the most recently used entry."""
    if key not in cache:
        return None
    cache.move_to_end(key)
    return cache[key]


def _put(cache: OrderedDict, key, value) -> None:
    while len(cache) >= CACHE_MAX:
        cache.popitem(last=False)  # least recently used
    cache[key] = value


def _span(ctx: PairContext, track: TrackAnalysis, full: dict | None, start_n: int,
          n: int) -> dict:
    """Lanes of ``track`` for samples [start_n, start_n + n), zero-padded outside the track
    (before its start when start_n < 0, past its end)."""
    if start_n < 0:
        lead = min(-start_n, n)
        rest = _span(ctx, track, full, 0, n - lead)
        return {lane: np.concatenate([np.zeros((lead,) + y.shape[1:], np.float32), y])
                for lane, y in rest.items()}
    if full is not None:
        return {lane: _fit(full[lane][start_n:start_n + n], n) for lane in LANES}
    lanes = load_lanes(track, ctx.sr, ctx.mono, start_n / ctx.sr, (start_n + n) / ctx.sr)
    return {lane: _fit(y, n) for lane, y in lanes.items()}


def source_length(ctx: PairContext, window_n: int) -> int:
    """Samples of A stretched onto a beat-matched window: the same bars at A's tempo."""
    return max(1, int(round(window_n * ctx.ratio)))


def _a_segment(ctx: PairContext, exit_choice: int, L: int, window_n: int):
    """A's tail for the window (window_n samples per lane) and its start sample in A."""
    key = (exit_choice, L, window_n)
    hit = _get(ctx.a_cache, key)
    if hit is not None:
        return hit
    a, sr = ctx.a, ctx.sr
    i = a.exits[exit_choice].bar
    s0 = int(round(a.downbeats[i] * sr))  # the exit downbeat is A's only grid anchor
    if not ctx.beatmatched:  # fallback: unstretched from the exit downbeat
        out = (_span(ctx, a, ctx.a_lanes, s0, window_n), s0)
    else:
        # the window's L bars at A's folded tempo; no clamp to A's duration: _span
        # zero-pads, so the stretch factor is exactly ctx.ratio
        n_src = source_length(ctx, window_n)
        src = _span(ctx, a, ctx.a_lanes, s0, n_src)
        if abs(n_src - window_n) <= int(round(SAME_LENGTH_S * sr)):
            lanes = {lane: _fit(y, window_n) for lane, y in src.items()}
        else:
            lanes = {lane: _fit(stretch_to_length(y, sr, window_n, ctx.quality), window_n)
                     for lane, y in src.items()}
        out = (lanes, s0)
    _put(ctx.a_cache, key, out)
    return out


def _b_segment(ctx: PairContext, entry_choice: int, L: int, key_shift: int, start_n: int,
               n: int) -> dict:
    """B's lead-in + post-roll (n samples from start_n), pitch-shifted as one piece."""
    key = (entry_choice, L, key_shift)
    hit = _get(ctx.b_cache, key)
    if hit is not None:
        return hit
    lanes = _span(ctx, ctx.b, ctx.b_lanes, start_n, n)
    if key_shift != 0:
        if not pitch_available():
            raise RuntimeError("key_shift needs the rubberband binary, which was not found")
        lanes = {lane: _fit(pitch_shift(y, ctx.sr, key_shift), n) for lane, y in lanes.items()}
    _put(ctx.b_cache, key, lanes)
    return lanes


def _eq_morph(y: np.ndarray, sr: int, s: LaneSetting, w: np.ndarray) -> np.ndarray:
    """y + w(t) * (eq(y) - y); a flat EQ leaves y untouched (the bands do not sum to y)."""
    if s.eq_low == 0.0 and s.eq_mid == 0.0 and s.eq_high == 0.0:
        return y
    e = ops.three_band_eq(y, sr, s.eq_low, s.eq_mid, s.eq_high)
    return y + _col(w, y) * (e - y)


def _fallback_fades(lane: str, fs: float, fe: float) -> tuple[float, float]:
    if lane not in FALLBACK_LOW_LANES:
        return fs, fe
    fe = min(fe, FALLBACK_LOW_END)
    return max(0.0, min(fs, fe - 1.0 / FADE_STEPS)), fe


# --------------------------------------------------------------------------- render


def render_window(recipe: Recipe, ctx: PairContext) -> RenderResult:
    a, b, sr = ctx.a, ctx.b, ctx.sr
    j = b.entries[recipe.entry_choice].bar
    L = _window_bars(recipe, a, b, ctx.m, ctx.beatmatched)

    # tempo-derived spans anchored on B's landing downbeat (see the module docstring)
    bar_s = bar_seconds(b)
    landing = int(round(b.downbeats[j] * sr))
    window_n = int(round(L * bar_s * sr))
    # < 0 only when even L = 4 does not fit before the landing: B's missing start is silence
    b_start = landing - window_n
    post_end = min(landing + int(round(POST_ROLL_BARS * bar_s * sr)),
                   int(round(b.duration * sr)))
    post_n = max(0, post_end - landing)

    a_seg, a_start = _a_segment(ctx, recipe.exit_choice, L, window_n)
    b_seg = _b_segment(ctx, recipe.entry_choice, L, recipe.key_shift, b_start, window_n + post_n)

    t = np.linspace(0.0, 1.0, window_n)
    one_bar = 1.0 / L
    a_out, b_out = {}, {}
    for lane in LANES:
        sa = recipe.a_lanes[lane]
        fs, fe = sa.fade_start, sa.fade_end
        if not ctx.beatmatched:
            fs, fe = _fallback_fades(lane, fs, fe)
        elif lane == "vocals" and abs(ctx.ratio - 1.0) > VOCAL_STRETCH_LIMIT:
            fs, fe = 0.0, min(fe, one_bar)  # never let a stretched vocal be heard
        ya = a_seg[lane]
        w_a = np.clip(t / max(fs, one_bar), 0.0, 1.0)  # EQ fades in over the first bar(s)
        ya = _eq_morph(ya, sr, sa, w_a) * _col(ops.fade_curve(window_n, fs, fe, "out"), ya)
        a_out[lane] = np.concatenate([ya, np.zeros((post_n,) + ya.shape[1:])]).astype(np.float32)

        sb = recipe.b_lanes[lane]
        yb = b_seg[lane][:window_n]
        s0 = min(sb.fade_end, 1.0 - one_bar)
        w_b = np.clip((1.0 - t) / (1.0 - s0), 0.0, 1.0)  # EQ released: exactly 0 at the landing
        fade_b = ops.fade_curve(window_n, sb.fade_start, sb.fade_end, "in")
        yb = _eq_morph(yb, sr, sb, w_b) * _col(fade_b, yb)
        b_out[lane] = np.concatenate([yb, b_seg[lane][window_n:]]).astype(np.float32)

    mix = (sum(a_out.values()) + sum(b_out.values())).astype(np.float32)
    return RenderResult(
        mix=mix, a_lanes=a_out, b_lanes=b_out, sr=sr,
        window_n=window_n, post_n=post_n, bar_n=bar_s * sr, length_bars=L,
        beatmatched=ctx.beatmatched,
        a_start_s=a_start / sr, b_start_s=b_start / sr, b_landing_s=landing / sr,
    )
