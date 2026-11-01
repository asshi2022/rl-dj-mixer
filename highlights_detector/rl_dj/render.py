"""Pair context and transition-window render (spec 2.2, 2.6, 2.7).

The window is B's lead-in: the ``L`` bars of B right before the drop (landing), with A's
tail laid over it. A starts on the downbeat of the chosen exit; when the tempos are
beat-matchable it is time-stretched so its beats fall on B's grid, otherwise (fallback) it
plays unstretched over a 4-bar window while its drums and bass leave by mid-window.
B always plays natively (pitch-shifted when ``key_shift != 0``), so the drop lands at
sample ``window_n`` with no tempo jump. Two bars of plain B follow as post-roll.

All spans are tempo-derived (constant tempo per track, spec 2.3): only B's landing downbeat
and A's exit downbeat come from the beat tracker. The window is ``L`` bars at B's local
tempo before the landing and A's source is the same ``L`` bars at A's local (folded) tempo
from the exit -- a missed downbeat or a half-rate intro in the tracker output cannot turn
the stretch into 0.25x-2x. The local tempo is ``precise_ibi`` over the beats of that span
(free of the tracker's 20 ms frame quantisation); it falls back to the track's global tempo
when there are too few regular beats or it is more than ``LOCAL_TEMPO_TOL`` off. The two
anchors are frame-quantised too: A's source starts where the local beat lines put A's exit
beat, shifted by B's landing-beat residual (``fit_beat``), so A's beats sit on B's beat line
rather than on two single 20 ms-quantised tracker beats. B's landing sample is unchanged.
``ctx.beatmatched`` is the global pre-check; a render whose actual factor
``n_src / window_n`` exceeds ``MAX_STRETCH`` takes the fallback path
(``RenderResult.beatmatched`` is False).

A is heard stretched only while B is audible: the leading bars of a recipe's window in
which every B lane is still silent are trimmed off (A's original plays through them, its
source start moves that many of its bars later, and the fades are re-expressed on the
shorter window; at least ``LENGTH_CHOICES[0]`` bars remain), and a stretch above ``LONG_STRETCH_LIMIT`` lasts at most
``LENGTH_CHOICES[0]`` bars.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field, replace

import numpy as np

from . import audio_ops as ops
from .beatgrid import beatmatchable, fit_beat, fold_tempo, precise_ibi
from .pitch import pitch_available, pitch_shift, stretch_to_length
from .recipe import BEATS_PER_BAR, FADE_STEPS, LANES, LENGTH_CHOICES, LaneSetting, Recipe
from .track_analysis import SEARCH_SR, TrackAnalysis, load_lanes

POST_ROLL_BARS = 2
FALLBACK_BARS = 4
FALLBACK_LOW_LANES = ("drums", "bass")
FALLBACK_LOW_END = 0.5  # A's drums/bass are gone by mid-window on the fallback path
# A's vocal is gone within the first bar when the stretch exceeds this (instruments still stretch)
VOCAL_STRETCH_LIMIT = 0.03
# a stretch above this is heard as A slowing down: its stretched part is <= LENGTH_CHOICES[0] bars
LONG_STRETCH_LIMIT = 0.02
# LRU size per cache. Task 9's search samples only the top 4 (exit, entry) pairs:
# <= 12 A keys (4 exits x 3 L) and <= 27 B keys (3 entries x 3 L x 3 shifts).
CACHE_MAX = 32
# segments whose EQ bands are kept (each is 3x a segment, so far fewer than CACHE_MAX);
# callers that group recipes by segment (search) hit it almost always
BANDS_MAX = 6
SAME_LENGTH_S = 0.002  # skip the stretch only when A's span is within 2 ms of the window
LOCAL_TEMPO_TOL = 0.03  # a local tempo further than this from the global one: irregular span
REGULAR_MIN_BEATS = 8  # a regular span has at least this many tracked beats ...
REGULAR_MEDIAN_S = 0.025  # ... median |residual| from its beat line at most this ...
REGULAR_P90_S = 0.050  # ... and 90th-percentile |residual| at most this
SPAN_EDGE_S = 0.05  # span limits are widened by this (a frame-quantised beat on the limit)
GRID_MIN_BEATS = 4  # fewer measurable beats: the grid offsets are NaN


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
    a_src_n: int = 0  # samples of A (from a_start_s) the window consumed
    stretch: float = 1.0  # actual stretch factor a_src_n / window_n (1.0 on the fallback path)
    # A's tracked beats mapped into the window vs B's tracked beats (|offset|, ms); NaN on
    # the fallback path or with fewer than GRID_MIN_BEATS measurable beats
    grid_offset_ms: float = float("nan")  # median
    grid_offset_p90_ms: float = float("nan")  # 90th percentile
    # side -> lane -> (start, end) of the fade in the window, after trims and safety rules
    fades: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.window_n is None:
            self.window_n = len(self.mix) - self.post_n


@dataclass(eq=False)
class PairContext:
    a: TrackAnalysis
    b: TrackAnalysis
    sr: int
    m: float  # tempo fold: a.bpm * m ~ b.bpm
    ratio: float  # b.bpm / (a.bpm * m), global tempos
    beatmatched: bool  # global pre-check (prescore, UI); each render decides on its own spans
    a_lanes: dict | None  # full-length lanes at sr (search mode); None -> load spans on demand
    b_lanes: dict | None
    quality: str = "search"
    mono: bool = True
    # (exit_choice, L, window_n, n_src, start sample) -> (lanes, start sample). window_n,
    # n_src and the start sample depend on the entry too (B's local tempo, a_shift), so
    # two entries with the same exit and L can need different A segments
    a_cache: OrderedDict = field(default_factory=OrderedDict, repr=False)
    # (entry, L, shift, start sample, n)
    b_cache: OrderedDict = field(default_factory=OrderedDict, repr=False)
    # (side, segment key) -> {lane: EQ bands}, filled lane by lane
    band_cache: OrderedDict = field(default_factory=OrderedDict, repr=False)
    # key_shift -> full-length shifted lanes of B, when they were prepared in advance
    b_shifted: dict | None = None

    @classmethod
    def build(cls, a: TrackAnalysis, b: TrackAnalysis, sr: int = SEARCH_SR, mono: bool = True,
              quality: str = "search", load: bool = True) -> "PairContext":
        """``load=False``: do not read whole tracks, for a few renders instead of a search."""
        m, ratio = fold_tempo(a.bpm, b.bpm)
        full = load and quality == "search"  # search: load each track once and slice
        return cls(
            a=a, b=b, sr=int(sr), m=float(m), ratio=float(ratio),
            beatmatched=beatmatchable(ratio),
            a_lanes=load_lanes(a, sr, mono) if full else None,
            b_lanes=load_lanes(b, sr, mono) if full else None,
            quality=quality, mono=mono,
        )


def bar_seconds(t: TrackAnalysis) -> float:
    """One bar at the track's tempo (4/4, constant tempo)."""
    return BEATS_PER_BAR * 60.0 / t.bpm


@dataclass(frozen=True)
class Spans:
    """What a render's spans derive from (seconds; independent of the sample rate)."""
    length_bars: int  # the rendered window, after the lead trim
    beatmatched: bool  # this render: global pre-check, |factor - 1| <= MAX_STRETCH, regular
    ibi_b: float  # seconds per beat of B over the window (local tempo)
    ibi_a: float  # seconds per beat of A over its source span, folded (local ibi / m)
    factor: float  # A's source span / the window (1.0 on the fallback path)
    a_shift: float = 0.0  # A's source start minus A's exit downbeat, seconds
    lead_bars: int = 0  # the recipe's leading B-silent bars trimmed off (A's original audio)


def b_silent_bars(recipe: Recipe, L: int) -> int:
    """Whole bars at the start of an L-bar window in which every B lane is still silent."""
    return int(math.floor(min(s.fade_start for s in recipe.b_lanes.values()) * L + 1e-9))


TRACKING_RATES = (1.0, 0.5, 2.0)  # beat_this may track a stretch double-time or half-rate


def _local_ibi(beats: np.ndarray, lo: float, hi: float,
               global_ibi: float) -> tuple[float, float, bool] | None:
    """(ibi, tracked_ibi, trusted) over [lo, hi].

    ``tracked_ibi`` is the precise local IBI of the tracked beats; when the stretch is
    tracked double-time or half-rate it is ~1/2 or 2x the track's beat, and ``ibi`` is
    the beat at the track's rate (tracked_ibi / rate). Too few regular beats: the global
    IBI, untrusted. None when the local tempo is more than LOCAL_TEMPO_TOL off the global
    one at every tracking rate: not a constant-tempo span of this track."""
    tracked = precise_ibi(beats, lo, hi)
    if tracked is None:
        return global_ibi, global_ibi, False
    for rate in TRACKING_RATES:
        if abs(tracked / (global_ibi * rate) - 1.0) <= LOCAL_TEMPO_TOL:
            return tracked / rate, tracked, True
    return None


def span_regular(beats: np.ndarray, anchor: float, ibi: float, lo: float, hi: float) -> bool:
    """Whether the beats in [lo, hi] sit on the line ``anchor + n * ibi``: at least
    REGULAR_MIN_BEATS beats, median |residual| <= REGULAR_MEDIAN_S, p90 <= REGULAR_P90_S.
    Half-rate or missed beats are on the line (n is rounded), jitter or drift is not;
    ``ibi`` is the tracked beats' own period (half the beat in a double-time stretch)."""
    t = np.asarray(beats, dtype=float)
    t = t[(t >= lo - SPAN_EDGE_S) & (t <= hi + SPAN_EDGE_S)]
    if len(t) < REGULAR_MIN_BEATS:
        return False
    r = np.abs(t - (anchor + np.round((t - anchor) / ibi) * ibi))
    return bool(np.median(r) <= REGULAR_MEDIAN_S and np.percentile(r, 90) <= REGULAR_P90_S)


def plan_spans(recipe: Recipe, a: TrackAnalysis, b: TrackAnalysis, m: float,
               beatmatched: bool) -> Spans:
    """L, path, local tempos and A's start refinement of one render.

    ``beatmatched`` is the pair's global pre-check. Otherwise L is the largest
    LENGTH_CHOICES value <= the recipe's L for which: A has L / m bars after the exit;
    L bars at B's *local* tempo fit before the landing (always true for L = 4: B's
    missing start is then zero-padded); the actual factor is within MAX_STRETCH; both
    B's lead-in and A's source span are regular constant-tempo spans (``span_regular``,
    local tempo within LOCAL_TEMPO_TOL of the global one); and, when the factor is more
    than LONG_STRETCH_LIMIT off 1, at most LENGTH_CHOICES[0] bars remain after trimming
    the leading B-silent bars (``b_silent_bars``). No such L: fallback path.
    """
    landing_s = float(b.downbeats[b.entries[recipe.entry_choice].bar])
    gb = 60.0 / b.bpm

    def b_local(n_bars):
        return _local_ibi(b.beats, landing_s - n_bars * BEATS_PER_BAR * gb, landing_s, gb)

    if beatmatched:
        i = a.exits[recipe.exit_choice].bar
        exit_s = float(a.downbeats[i])
        ga = 60.0 / a.bpm
        a_bars = math.floor((a.n_bars - i) * m)
        cands = [c for c in LENGTH_CHOICES if c <= recipe.length_bars and c <= a_bars]
        for L in sorted(cands or [LENGTH_CHOICES[0]], reverse=True):
            loc_b = b_local(L)
            loc_a = _local_ibi(a.beats, exit_s, exit_s + L * BEATS_PER_BAR * ga / m, ga)
            if loc_b is None or loc_a is None:
                continue  # a local tempo far from the global one: not a regular span
            (ibi_b, trk_b, trust_b), (ibi_a_raw, trk_a, trust_a) = loc_b, loc_a
            win_s = L * BEATS_PER_BAR * ibi_b
            if L > LENGTH_CHOICES[0] and win_s > landing_s + 1e-6:
                continue  # L bars at B's local tempo start before B's beginning
            ibi_a = ibi_a_raw / m
            factor = ibi_a / ibi_b
            if not beatmatchable(factor):
                continue
            # the trimmed window keeps LENGTH_CHOICES[0] bars: a shorter blend is a cut
            lead = min(b_silent_bars(recipe, L), L - LENGTH_CHOICES[0])
            if (L - lead > LENGTH_CHOICES[0]
                    and abs(factor - 1.0) > LONG_STRETCH_LIMIT):
                continue  # A would be heard slowed down for too long
            # anchors on the local beat lines (only where the local tempo is trusted)
            src_s = win_s * factor
            # (on the tracked beats' own line: a double-time stretch is regular too)
            exit_fit = (fit_beat(a.beats, exit_s, trk_a, exit_s, exit_s + src_s)
                        if trust_a else exit_s)
            land_fit = (fit_beat(b.beats, landing_s, trk_b, landing_s - win_s, landing_s)
                        if trust_b else landing_s)
            if not (span_regular(b.beats, land_fit, trk_b, landing_s - win_s, landing_s)
                    and span_regular(a.beats, exit_fit, trk_a, exit_s, exit_s + src_s)):
                continue
            shift = (exit_fit - exit_s) - factor * (land_fit - landing_s)
            shift += lead * BEATS_PER_BAR * ibi_a  # A's own bars play through the trim
            return Spans(L - lead, True, ibi_b, ibi_a, factor, shift, lead)
    L = FALLBACK_BARS  # not beat-matchable, or no regular constant-tempo span: fallback
    loc_b = b_local(L)
    ibi_b = loc_b[0] if loc_b is not None else gb
    return Spans(L, False, ibi_b, ibi_b, 1.0)


def grid_offsets(a: TrackAnalysis, b: TrackAnalysis, exit_s: float, a_start_s: float,
                 src_s: float, win_s: float, b_start_s: float, ibi_a: float,
                 ibi_b: float) -> tuple[float, float]:
    """(median, p90) |offset| in ms between A's tracked beats in [a_start, a_start + src)
    mapped into the window (x win / src) and the nearest tracked B beat.

    Skipped: A's beats between the window's beats (more than a quarter beat off the
    folded period ``ibi_a`` = A's beat / m, counted from the exit beat ``exit_s``: the
    in-between beats of double-time-tracked stretches, and every 2nd A beat when A is
    folded at m = 0.5) and
    positions with no B beat within half a beat (holes in B's beat list). NaN with fewer
    than GRID_MIN_BEATS measurable beats."""
    t = np.asarray(a.beats, dtype=float)
    t = t[(t >= a_start_s - SPAN_EDGE_S) & (t < a_start_s + src_s - SPAN_EDGE_S)]
    ph = (t - exit_s) / ibi_a
    t = t[np.abs(ph - np.round(ph)) < 0.25]
    pos = (t - a_start_s) * (win_s / src_s)
    bb = np.asarray(b.beats, dtype=float) - b_start_s
    bb = bb[(bb >= -ibi_b) & (bb <= win_s + ibi_b)]
    if len(bb) == 0 or len(pos) == 0:
        return float("nan"), float("nan")
    off = np.abs(pos[:, None] - bb[None, :]).min(axis=1)
    off = off[off <= 0.5 * ibi_b]
    if len(off) < GRID_MIN_BEATS:
        return float("nan"), float("nan")
    return float(np.median(off) * 1000.0), float(np.percentile(off, 90) * 1000.0)


def window_length(recipe: Recipe, a: TrackAnalysis, b: TrackAnalysis) -> int:
    """The effective L that ``render_window`` uses for this recipe and pair."""
    m, ratio = fold_tempo(a.bpm, b.bpm)
    return plan_spans(recipe, a, b, m, beatmatchable(ratio)).length_bars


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


def _put(cache: OrderedDict, key, value, limit: int | None = None) -> None:
    while len(cache) >= (CACHE_MAX if limit is None else limit):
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


def _a_segment(ctx: PairContext, exit_choice: int, L: int, window_n: int, n_src: int,
               a_shift: float = 0.0):
    """A's tail for the window (window_n samples per lane), its start sample in A and its
    cache key:
    n_src samples from the exit downbeat (+ ``a_shift`` s) stretched to window_n
    (n_src = window_n on the fallback path: unstretched)."""
    a, sr = ctx.a, ctx.sr
    i = a.exits[exit_choice].bar
    s0 = int(round((a.downbeats[i] + a_shift) * sr))  # the exit beat is A's only anchor
    key = (exit_choice, L, window_n, n_src, s0)
    hit = _get(ctx.a_cache, key)
    if hit is not None:
        return hit
    # no clamp to A's duration: _span zero-pads, so the factor is exactly n_src / window_n
    src = _span(ctx, a, ctx.a_lanes, s0, n_src)
    if abs(n_src - window_n) <= int(round(SAME_LENGTH_S * sr)):
        lanes = {lane: _fit(y, window_n) for lane, y in src.items()}
    else:
        lanes = {lane: _fit(stretch_to_length(y, sr, window_n, ctx.quality), window_n)
                 for lane, y in src.items()}
    out = (lanes, s0, key)
    _put(ctx.a_cache, key, out)
    return out


def _b_segment(ctx: PairContext, entry_choice: int, L: int, key_shift: int, start_n: int,
               n: int):
    """B's lead-in + post-roll (n samples from start_n), pitch-shifted as one piece, and
    its cache key."""
    key = (entry_choice, L, key_shift, start_n, n)
    hit = _get(ctx.b_cache, key)
    if hit is not None:
        return hit, key
    if key_shift != 0 and ctx.b_shifted is not None:
        lanes = _span(ctx, ctx.b, ctx.b_shifted[key_shift], start_n, n)
        _put(ctx.b_cache, key, lanes)
        return lanes, key
    lanes = _span(ctx, ctx.b, ctx.b_lanes, start_n, n)
    if key_shift != 0:
        if not pitch_available():
            raise RuntimeError("key_shift needs the rubberband binary, which was not found")
        lanes = {lane: _fit(pitch_shift(y, ctx.sr, key_shift), n) for lane, y in lanes.items()}
    _put(ctx.b_cache, key, lanes)
    return lanes, key


def _bands(ctx: PairContext, side: str, key, lane: str, y: np.ndarray):
    """EQ bands of one lane of a cached segment. Only the search keeps them: a final render
    uses each segment once."""
    if ctx.quality != "search":
        return ops.eq_bands(y, ctx.sr)
    entry = _get(ctx.band_cache, (side, key))
    if entry is None:
        entry = {}
        _put(ctx.band_cache, (side, key), entry, BANDS_MAX)
    if lane not in entry:
        entry[lane] = ops.eq_bands(y, ctx.sr)
    return entry[lane]


def _eq_morph(y: np.ndarray, bands, s: LaneSetting, w: np.ndarray) -> np.ndarray:
    """y + w(t) * (eq(y) - y); a flat EQ leaves y untouched (the bands do not sum to y).
    ``bands()`` gives y's EQ bands."""
    if s.eq_low == 0.0 and s.eq_mid == 0.0 and s.eq_high == 0.0:
        return y
    e = ops.mix_bands(bands(), s.eq_low, s.eq_mid, s.eq_high)
    return y + _col(w, y) * (e - y)


def _trim_fade(s: LaneSetting, lead: int, L: int, fade_out: bool) -> LaneSetting:
    """``s`` (on the recipe's lead + L bar window) on the window without its first ``lead``
    bars. A fade-out squeezed under one bar by the trim takes one bar from the start."""
    def f(x):
        return float(np.clip((x * (lead + L) - lead) / L, 0.0, 1.0))
    fs, fe = f(s.fade_start), f(s.fade_end)
    if fade_out:
        fe = max(fe, min(1.0, fs + 1.0 / L))
    return replace(s, fade_start=fs, fade_end=fe)


def _fallback_fades(lane: str, fs: float, fe: float) -> tuple[float, float]:
    if lane not in FALLBACK_LOW_LANES:
        return fs, fe
    fe = min(fe, FALLBACK_LOW_END)
    return max(0.0, min(fs, fe - 1.0 / FADE_STEPS)), fe


# --------------------------------------------------------------------------- render


def render_window(recipe: Recipe, ctx: PairContext) -> RenderResult:
    a, b, sr = ctx.a, ctx.b, ctx.sr
    j = b.entries[recipe.entry_choice].bar
    spans = plan_spans(recipe, a, b, ctx.m, ctx.beatmatched)
    L, beatmatched = spans.length_bars, spans.beatmatched

    # tempo-derived spans anchored on B's landing downbeat (see the module docstring)
    bar_s = BEATS_PER_BAR * spans.ibi_b  # one bar of B at its local tempo
    landing = int(round(b.downbeats[j] * sr))
    window_n = int(round(L * bar_s * sr))
    n_src = max(1, int(round(L * BEATS_PER_BAR * spans.ibi_a * sr))) if beatmatched else window_n
    # < 0 only when even L = 4 does not fit before the landing: B's missing start is silence
    b_start = landing - window_n
    post_end = min(landing + int(round(POST_ROLL_BARS * bar_s * sr)),
                   int(round(b.duration * sr)))
    post_n = max(0, post_end - landing)

    a_seg, a_start, a_key = _a_segment(ctx, recipe.exit_choice, L, window_n, n_src, spans.a_shift)
    b_seg, b_key = _b_segment(ctx, recipe.entry_choice, L, recipe.key_shift, b_start,
                              window_n + post_n)

    a_set, b_set = recipe.a_lanes, recipe.b_lanes
    if spans.lead_bars:
        k = spans.lead_bars
        a_set = {lane: _trim_fade(s, k, L, True) for lane, s in a_set.items()}
        b_set = {lane: _trim_fade(s, k, L, False) for lane, s in b_set.items()}

    t = np.linspace(0.0, 1.0, window_n)
    one_bar = 1.0 / L
    a_out, b_out, fades = {}, {}, {"a": {}, "b": {}}
    for lane in LANES:
        sa = a_set[lane]
        fs, fe = sa.fade_start, sa.fade_end
        if not beatmatched:
            fs, fe = _fallback_fades(lane, fs, fe)
        elif lane == "vocals" and abs(spans.factor - 1.0) > VOCAL_STRETCH_LIMIT:
            fs, fe = 0.0, min(fe, one_bar)  # never let a stretched vocal be heard
        fades["a"][lane] = (fs, fe)
        fades["b"][lane] = (b_set[lane].fade_start, b_set[lane].fade_end)
        ya = a_seg[lane]
        w_a = np.clip(t / max(fs, one_bar), 0.0, 1.0)  # EQ fades in over the first bar(s)
        ya = _eq_morph(ya, lambda: _bands(ctx, "a", a_key, lane, a_seg[lane]), sa, w_a) * _col(ops.fade_curve(window_n, fs, fe, "out"), ya)
        a_out[lane] = np.concatenate([ya, np.zeros((post_n,) + ya.shape[1:])]).astype(np.float32)

        sb = b_set[lane]
        yb = b_seg[lane][:window_n]
        s0 = min(sb.fade_end, 1.0 - one_bar)
        w_b = np.clip((1.0 - t) / (1.0 - s0), 0.0, 1.0)  # EQ released: exactly 0 at the landing
        fade_b = ops.fade_curve(window_n, sb.fade_start, sb.fade_end, "in")
        yb = _eq_morph(yb, lambda: _bands(ctx, "b", b_key, lane, b_seg[lane][:window_n]),
                       sb, w_b) * _col(fade_b, yb)
        b_out[lane] = np.concatenate([yb, b_seg[lane][window_n:]]).astype(np.float32)

    mix = (sum(a_out.values()) + sum(b_out.values())).astype(np.float32)
    off_med = off_p90 = float("nan")
    if beatmatched:
        exit_s = float(a.downbeats[a.exits[recipe.exit_choice].bar])
        off_med, off_p90 = grid_offsets(a, b, exit_s, a_start / sr, n_src / sr, window_n / sr,
                                        b_start / sr, spans.ibi_a, spans.ibi_b)
    return RenderResult(
        mix=mix, a_lanes=a_out, b_lanes=b_out, sr=sr,
        window_n=window_n, post_n=post_n, bar_n=bar_s * sr, length_bars=L,
        beatmatched=beatmatched,
        a_start_s=a_start / sr, b_start_s=b_start / sr, b_landing_s=landing / sr,
        a_src_n=n_src, stretch=n_src / window_n if beatmatched else 1.0,
        grid_offset_ms=off_med, grid_offset_p90_ms=off_p90, fades=fades,
    )
