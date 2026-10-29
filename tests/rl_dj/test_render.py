import numpy as np
import pytest

from highlights_detector.rl_dj import render as render_mod
from highlights_detector.rl_dj.beatgrid import MAX_STRETCH
from highlights_detector.rl_dj.pitch import pitch_available
from highlights_detector.rl_dj.recipe import LANES
from highlights_detector.rl_dj.render import PairContext, RenderResult, render_window
from tests.rl_dj.conftest import SR, flat_lane, make_recipe

BAR_N = 2.0 * SR  # 120 BPM -> 2 s per bar
EQ = (-12.0, -6.0, 3.0)
needs_rb = pytest.mark.skipif(not pitch_available(), reason="rubberband not installed")


def _pair(track_factory, a_kw=None, b_kw=None):
    a = track_factory(name="a", **(a_kw or {}))
    b = track_factory(name="b", freqs={"vocals": 330.0, "drums": 98.0, "bass": 70.0,
                                       "other": 440.0}, **(b_kw or {}))
    return a, b


def _peak_hz(y, sr):
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    return float(np.fft.rfftfreq(len(y), 1.0 / sr)[int(np.argmax(spec))])


def test_landing_at_window_end(track_factory):
    a, b = _pair(track_factory)
    ctx = PairContext.build(a, b)
    res = render_window(make_recipe(length_bars=8), ctx)
    assert isinstance(res, RenderResult)
    assert res.length_bars == 8
    assert res.bar_n == pytest.approx(BAR_N)
    assert abs(res.window_n - round(res.length_bars * res.bar_n)) <= 1
    assert res.post_n == pytest.approx(2 * BAR_N, abs=1)
    assert len(res.mix) == res.window_n + res.post_n
    for lane in LANES:
        assert len(res.a_lanes[lane]) == len(res.mix)
        assert len(res.b_lanes[lane]) == len(res.mix)
    assert res.mix.dtype == np.float32
    np.testing.assert_allclose(res.mix, sum(res.a_lanes.values()) + sum(res.b_lanes.values()),
                               atol=1e-6)


def test_a_silent_after_window_b_full_at_landing(track_factory):
    a, b = _pair(track_factory)
    ctx = PairContext.build(a, b)
    j = b.entries[0].bar
    landing = round(b.downbeats[j] * SR)
    lane_a = flat_lane(eq=EQ, fade=(0.25, 0.875))
    lane_b = flat_lane(eq=EQ, fade=(0.125, 0.875))
    res = render_window(make_recipe(length_bars=4, a=lane_a, b=lane_b), ctx)
    w = res.window_n
    for lane in LANES:
        assert np.max(np.abs(res.a_lanes[lane][w - 10:])) == 0.0
        raw = ctx.b_lanes[lane][landing - 10:landing]
        # gain is exactly 1 after fade_end; the EQ morph weight is ~0 here (exactly 0 at w-1)
        np.testing.assert_allclose(res.b_lanes[lane][w - 10:w], raw, atol=1e-3)
        assert res.b_lanes[lane][w - 1] == pytest.approx(raw[-1], abs=1e-6)
        # post-roll is raw B, no gain, no EQ
        np.testing.assert_array_equal(res.b_lanes[lane][w:],
                                      ctx.b_lanes[lane][landing:landing + res.post_n])
        # mid-window B is equalised (differs from raw B)
        mid = slice(w // 2, w // 2 + 2000)
        raw_mid = ctx.b_lanes[lane][landing - w + w // 2:landing - w + w // 2 + 2000]
        assert np.max(np.abs(res.b_lanes[lane][mid] - raw_mid)) > 1e-2


def test_b_gain_exactly_one_at_last_window_sample(track_factory):
    a, b = _pair(track_factory)
    ctx = PairContext.build(a, b)
    landing = round(b.downbeats[b.entries[0].bar] * SR)
    res = render_window(make_recipe(b=flat_lane(fade=(0.0, 1.0))), ctx)
    w = res.window_n
    for lane in LANES:
        assert res.b_lanes[lane][w - 1] == ctx.b_lanes[lane][landing - 1]


def test_window_is_b_native_lead_in(track_factory):
    """B in the window is B's own audio: the L bars (at B's tempo) before downbeat j."""
    a, b = _pair(track_factory)
    ctx = PairContext.build(a, b)
    j = b.entries[0].bar
    start = round(b.downbeats[j - 4] * SR)
    res = render_window(make_recipe(length_bars=4, b=flat_lane(fade=(0.0, 0.125))), ctx)
    w = res.window_n
    tail = slice(w // 2, w)  # gain 1, flat EQ
    for lane in LANES:
        np.testing.assert_array_equal(res.b_lanes[lane][tail],
                                      ctx.b_lanes[lane][start + w // 2:start + w])


def test_a_beats_aligned_to_b_grid(track_factory):
    """A at 125 BPM is stretched so its beats fall on B's 120 BPM grid inside the window."""
    a, b = _pair(track_factory, a_kw=dict(bpm=125.0, clicks=True, n_bars=40))
    ctx = PairContext.build(a, b)
    assert ctx.beatmatched and ctx.m == 1.0
    res = render_window(make_recipe(length_bars=4, a=flat_lane(fade=(0.875, 1.0))), ctx)
    e = np.square(res.a_lanes["drums"][: res.window_n].astype(np.float64))
    beat_n = res.bar_n / 4
    half = int(beat_n / 4)
    # Unstretched A would drift 20 ms per beat (0.26 s by beat 13). The search-mode phase
    # vocoder (93 ms frames) smears/doubles clicks by up to ~30 ms, so allow 40 ms per beat
    # and require no drift across the window.
    tol = 0.040 * SR
    ks, errs = [], []
    for k in range(int(4 * res.length_bars * 0.85)):
        c = int(round(k * beat_n))
        lo = max(0, c - half)
        seg = e[lo:c + half]
        around = e[max(0, c - int(beat_n / 2)):c + int(beat_n / 2)].sum()
        assert seg.sum() > 0.8 * around > 0, k  # the click sits near this beat
        centroid = lo + float(np.sum(np.arange(len(seg)) * seg) / seg.sum())
        assert abs(centroid - c) <= tol, (k, (centroid - c) / SR)
        ks.append(k)
        errs.append((centroid - c) / SR)
    slope = np.polyfit(ks, errs, 1)[0]
    assert abs(slope) < 0.005, slope  # s per beat


def test_half_double_is_beatmatched(track_factory):
    a, b = _pair(track_factory, a_kw=dict(bpm=60.0, n_bars=16, entries=(8,), exits=(8,)))
    ctx = PairContext.build(a, b)
    assert ctx.beatmatched
    assert ctx.m == 2.0
    res = render_window(make_recipe(length_bars=8), ctx)
    assert res.beatmatched
    assert res.length_bars == 8
    assert len(res.mix) == res.window_n + res.post_n


def test_far_tempos_fall_back(track_factory):
    a, b = _pair(track_factory, a_kw=dict(bpm=85.7), b_kw=dict(bpm=142.9, n_bars=40))
    ctx = PairContext.build(a, b)
    assert not ctx.beatmatched
    res = render_window(make_recipe(length_bars=16), ctx)
    assert not res.beatmatched
    assert res.length_bars == 4
    assert len(res.mix) == res.window_n + res.post_n
    assert np.all(np.isfinite(res.mix))


def test_fallback_drops_a_drums_and_bass_by_half(track_factory):
    a, b = _pair(track_factory, a_kw=dict(bpm=85.7), b_kw=dict(bpm=142.9, n_bars=40))
    ctx = PairContext.build(a, b)
    res = render_window(make_recipe(a=flat_lane(fade=(0.75, 1.0))), ctx)
    half = res.window_n // 2
    for lane in ("drums", "bass"):
        assert np.max(np.abs(res.a_lanes[lane][half + 1:])) == 0.0
        assert np.max(np.abs(res.a_lanes[lane][: half // 2])) > 0.05
    # other lanes keep their own fade
    assert np.max(np.abs(res.a_lanes["other"][half:half + 4000])) > 0.05


def test_fallback_a_is_unstretched(track_factory):
    a, b = _pair(track_factory, a_kw=dict(bpm=85.7), b_kw=dict(bpm=142.9, n_bars=40))
    ctx = PairContext.build(a, b)
    a0 = round(a.downbeats[a.exits[0].bar] * SR)
    res = render_window(make_recipe(a=flat_lane(fade=(0.875, 1.0))), ctx)
    n = int(res.window_n * 0.8)
    np.testing.assert_array_equal(res.a_lanes["other"][:n], ctx.a_lanes["other"][a0:a0 + n])


def test_length_clipped_when_drop_is_early(track_factory):
    a, b = _pair(track_factory, b_kw=dict(entries=(5,)))
    ctx = PairContext.build(a, b)
    res = render_window(make_recipe(length_bars=16), ctx)
    assert res.length_bars == 4
    assert abs(res.window_n - 4 * BAR_N) <= 1


def test_length_clipped_when_exit_is_late(track_factory):
    a, b = _pair(track_factory, a_kw=dict(exits=(24,)))  # 32 bars -> 8 bars after the exit
    ctx = PairContext.build(a, b)
    res = render_window(make_recipe(length_bars=16), ctx)
    assert res.length_bars == 8


def test_post_roll_clamped_at_b_end(track_factory):
    a, b = _pair(track_factory, b_kw=dict(entries=(31,)))
    ctx = PairContext.build(a, b)
    res = render_window(make_recipe(), ctx)
    landing = round(b.downbeats[31] * SR)
    assert res.post_n == round(b.duration * SR) - landing
    assert len(res.mix) == res.window_n + res.post_n


def test_stretched_a_is_cached(track_factory, monkeypatch):
    a, b = _pair(track_factory, a_kw=dict(bpm=125.0, n_bars=40))
    ctx = PairContext.build(a, b)
    r1 = render_window(make_recipe(length_bars=4), ctx)
    calls = []
    orig = render_mod.stretch_to_length
    monkeypatch.setattr(render_mod, "stretch_to_length",
                        lambda *args, **kw: calls.append(1) or orig(*args, **kw))
    r2 = render_window(make_recipe(length_bars=4, a=flat_lane(eq=EQ)), ctx)
    assert calls == []
    assert len(r1.mix) == len(r2.mix)


def test_cache_is_lru(track_factory, monkeypatch):
    """A cache hit refreshes recency: the oldest *unused* segment is evicted."""
    monkeypatch.setattr(render_mod, "CACHE_MAX", 2)
    a, b = _pair(track_factory)
    ctx = PairContext.build(a, b)

    def a_keys():
        return [k[:2] for k in ctx.a_cache]

    render_window(make_recipe(length_bars=4), ctx)
    render_window(make_recipe(length_bars=8), ctx)
    render_window(make_recipe(length_bars=4), ctx)  # hit: (0, 4) becomes most recent
    render_window(make_recipe(length_bars=16), ctx)  # evicts (0, 8), not (0, 4)
    assert a_keys() == [(0, 4), (0, 16)]
    b_keys = [k[:2] for k in ctx.b_cache]
    assert b_keys == [(0, 4), (0, 16)]


def test_half_tempo_a_bounds_length_in_its_own_bars(track_factory, monkeypatch):
    """m = 0.5: L bars of B need 2L bars of A; L shrinks and A is not over-stretched."""
    a, b = _pair(track_factory, a_kw=dict(bpm=140.0, exits=(24,)),
                 b_kw=dict(bpm=70.0, n_bars=24, entries=(16,)))
    ctx = PairContext.build(a, b)
    assert ctx.m == 0.5
    seen = []
    orig = render_mod._span
    monkeypatch.setattr(render_mod, "_span",
                        lambda c, t, full, s0, n: (seen.append((t is a, n)), orig(c, t, full, s0, n))[1])
    res = render_window(make_recipe(length_bars=8), ctx)
    assert res.length_bars == 4  # 8 A bars after the exit = 4 B bars
    n_src = [n for is_a, n in seen if is_a][0]
    assert abs(n_src / res.window_n - ctx.ratio) <= MAX_STRETCH
    assert n_src / res.window_n == pytest.approx(1.0 / ctx.ratio, abs=1e-3)


def test_small_tempo_difference_is_still_stretched(track_factory, monkeypatch):
    """n_src / window_n = 1.0008 over 30 s is 24 ms of drift: it must be stretched."""
    bpm_b = 128.0
    a, b = _pair(track_factory, a_kw=dict(bpm=bpm_b / 1.0008, n_bars=48, exits=(24,)),
                 b_kw=dict(bpm=bpm_b, n_bars=48, entries=(24,)))
    ctx = PairContext.build(a, b)
    calls = []
    orig = render_mod.stretch_to_length
    monkeypatch.setattr(render_mod, "stretch_to_length",
                        lambda y, sr, n, q: (calls.append((len(y), n)), orig(y, sr, n, q))[1])
    res = render_window(make_recipe(length_bars=16), ctx)
    assert abs(res.window_n / SR - 30.0) < 1e-3
    assert calls, "a 24 ms mismatch must not skip the stretch"
    n_src, n_out = calls[0]
    assert n_out == res.window_n
    assert n_src / n_out == pytest.approx(1.0008, abs=1e-4)
    # the mapping puts A's last window beat on B's last beat before the landing (within 2 ms)
    i = a.exits[0].bar
    k = int(np.argmin(np.abs(a.beats - a.downbeats[i])))
    nb = 4 * res.length_bars
    src_beat = (a.beats[k + nb - 1] - a.beats[k]) * SR
    out_beat = src_beat * n_out / n_src
    assert abs(out_beat - (res.window_n - res.bar_n / 4)) <= 0.002 * SR
    # and the low-level stretch really changes the length at this rate
    y = np.random.default_rng(0).standard_normal(SR).astype(np.float32)
    assert len(render_mod.ops.time_stretch(y, 1.0008)) != len(y)


def test_a_start_is_unequalised(track_factory):
    """w_a = 0 at the window start: A there is raw A x fade gain (Task 10 start seam)."""
    a, b = _pair(track_factory)
    ctx = PairContext.build(a, b)
    rec = make_recipe(a=flat_lane(eq=(-12.0, -6.0, 3.0), fade=(0.5, 1.0)))
    res = render_window(rec, ctx)
    s0 = round(res.a_start_s * SR)
    for lane in LANES:
        raw = ctx.a_lanes[lane][s0:s0 + 10]  # fade gain is 1 before fade_start
        assert res.a_lanes[lane][0] == raw[0]
        np.testing.assert_allclose(res.a_lanes[lane][:10], raw, atol=1e-5)


def test_render_is_deterministic(track_factory):
    a, b = _pair(track_factory)
    rec = make_recipe(length_bars=8, a=flat_lane(eq=EQ, fade=(0.25, 0.75)))
    m1 = render_window(rec, PairContext.build(a, b)).mix
    m2 = render_window(rec, PairContext.build(a, b)).mix
    np.testing.assert_array_equal(m1, m2)


def test_key_shift_without_rubberband_raises(track_factory, monkeypatch):
    a, b = _pair(track_factory)
    ctx = PairContext.build(a, b)
    monkeypatch.setattr(render_mod, "pitch_available", lambda: False)
    with pytest.raises(RuntimeError):
        render_window(make_recipe(key_shift=1), ctx)


@needs_rb
def test_key_shift_changes_b_pitch(track_factory):
    a, b = _pair(track_factory)
    ctx = PairContext.build(a, b)
    res0 = render_window(make_recipe(key_shift=0), ctx)
    res1 = render_window(make_recipe(key_shift=1), ctx)
    w = res1.window_n
    # B "other" is a 440 Hz tone; post-roll is raw (shifted) B
    assert _peak_hz(res0.b_lanes["other"][w:], SR) == pytest.approx(440.0, abs=2.0)
    assert _peak_hz(res1.b_lanes["other"][w:], SR) == pytest.approx(440.0 * 2 ** (1 / 12), abs=3.0)
    # A is untouched by the key shift
    np.testing.assert_array_equal(res0.a_lanes["other"], res1.a_lanes["other"])


def test_final_mode_stereo_spans(track_factory):
    a = track_factory(name="a", sr=44100, stereo=True, n_bars=24, exits=(8,))
    b = track_factory(name="b", sr=44100, stereo=True, n_bars=24, entries=(12,))
    ctx = PairContext.build(a, b, sr=44100, mono=False, quality="final")
    res = render_window(make_recipe(b=flat_lane(eq=EQ, fade=(0.0, 0.5))), ctx)
    assert res.sr == 44100
    assert res.mix.shape == (res.window_n + res.post_n, 2)
    assert abs(res.window_n - 4 * 2.0 * 44100) <= 1
    for lane in LANES:
        assert res.b_lanes[lane].shape == res.mix.shape
        assert res.a_lanes[lane].shape == res.mix.shape
    # right channel was written at half amplitude; EQ/gains act per channel
    left, right = res.b_lanes["other"][:, 0], res.b_lanes["other"][:, 1]
    np.testing.assert_allclose(right, 0.5 * left, atol=1e-5)


def test_a_cache_respects_window_length(track_factory):
    """Two entries reuse the same exit; a grid glitch in one lead-in (downbeat j-L moved by
    0.1 s) no longer changes the window: its length is tempo-derived."""
    a, b = _pair(track_factory, b_kw=dict(entries=(16, 24)))
    b.downbeats[12] -= 0.1
    ctx = PairContext.build(a, b)
    r0 = render_window(make_recipe(entry_choice=0), ctx)
    r1 = render_window(make_recipe(entry_choice=1), ctx)
    assert r0.window_n == r1.window_n == round(4 * BAR_N)
    for res in (r0, r1):
        assert len(res.mix) == res.window_n + res.post_n
        for lane in LANES:
            assert len(res.a_lanes[lane]) == len(res.mix)


@needs_rb
def test_final_mode_stereo_stretch_and_key_shift(track_factory):
    a = track_factory(name="a", sr=44100, stereo=True, bpm=125.0, n_bars=24, exits=(8,),
                      clicks=True)
    b = track_factory(name="b", sr=44100, stereo=True, n_bars=24, entries=(12,))
    ctx = PairContext.build(a, b, sr=44100, mono=False, quality="final")
    assert ctx.beatmatched and ctx.a_lanes is None
    res = render_window(make_recipe(key_shift=1, a=flat_lane(fade=(0.875, 1.0))), ctx)
    sr = 44100
    j = b.entries[0].bar
    landing = round(b.downbeats[j] * sr)
    assert res.mix.shape == (res.window_n + res.post_n, 2)
    for lane in LANES:
        assert res.a_lanes[lane].shape == res.mix.shape
        assert res.b_lanes[lane].shape == res.mix.shape
    assert res.window_n == round(4 * (4 * 60.0 / b.bpm) * sr)  # L bars at B's tempo
    assert abs(res.window_n - 4 * 2.0 * sr) <= 1
    assert round(res.b_landing_s * sr) == landing
    assert res.b_landing_s - res.b_start_s == pytest.approx(res.window_n / sr, abs=1 / sr)
    # A (stretched by rubberband) keeps its clicks on B's beats up to the landing
    e = np.square(res.a_lanes["drums"][: res.window_n, 0].astype(np.float64))
    beat_n = res.bar_n / 4
    half = int(beat_n / 4)
    for k in range(1, 4 * res.length_bars):
        c = int(round(k * beat_n))
        seg = e[c - half:c + half]
        centroid = c - half + float(np.sum(np.arange(len(seg)) * seg) / seg.sum())
        assert abs(centroid - c) <= 0.010 * sr, (k, (centroid - c) / sr)


def _vocal_ctx(track_factory, a_bpm, b_bpm):
    a = track_factory(name="a", bpm=a_bpm, n_bars=40)
    b = track_factory(name="b", bpm=b_bpm, n_bars=40, freqs={"vocals": 330.0})
    return PairContext.build(a, b)


def test_a_vocal_gone_after_first_bar_when_stretched(track_factory):
    # 7 % stretch (A 100 -> B 93 BPM): audible on a vocal. (93.7 -> 85.7 is 8.5 %: fallback now.)
    ctx = _vocal_ctx(track_factory, 100.0, 93.0)
    assert ctx.beatmatched and abs(ctx.ratio - 1) > render_mod.VOCAL_STRETCH_LIMIT
    res = render_window(make_recipe(length_bars=4, a=flat_lane(fade=(0.0, 1.0))), ctx)
    one_bar = res.window_n // res.length_bars
    assert np.max(np.abs(res.a_lanes["vocals"][one_bar + 2:])) == 0.0
    assert np.max(np.abs(res.a_lanes["vocals"][: one_bar // 4])) > 0.0
    # instrumental stems still stretch through the window
    assert np.max(np.abs(res.a_lanes["other"][res.window_n // 2: res.window_n - 100])) > 0.0


def test_a_vocal_untouched_for_small_stretch(track_factory):
    ctx = _vocal_ctx(track_factory, 100.0, 102.0)  # ratio 1.02
    assert ctx.beatmatched and abs(ctx.ratio - 1) <= render_mod.VOCAL_STRETCH_LIMIT
    res = render_window(make_recipe(length_bars=4, a=flat_lane(fade=(0.0, 1.0))), ctx)
    one_bar = res.window_n // res.length_bars
    assert np.max(np.abs(res.a_lanes["vocals"][one_bar * 2: one_bar * 3])) > 0.0


# --------------------------------------------------------------------------- tempo-derived spans
# The window and A's source span come from the tempos, not from raw beat-tracker positions:
# a missed/extra downbeat or a half-rate intro must not change the stretch factor.


def _capture_stretch(monkeypatch):
    calls = []
    orig = render_mod.stretch_to_length
    monkeypatch.setattr(render_mod, "stretch_to_length",
                        lambda y, sr, n, q: (calls.append((len(y), n)), orig(y, sr, n, q))[1])
    return calls


def _assert_clicks_on_b_grid(res, n_beats=None):
    """A's clicks (drums lane) sit on B's beats, counted back from the landing."""
    e = np.square(res.a_lanes["drums"][: res.window_n].astype(np.float64))
    beat_n = res.bar_n / 4
    half = int(beat_n / 4)
    tol = 0.040 * SR  # search-mode phase vocoder smear, as in test_a_beats_aligned_to_b_grid
    n_beats = n_beats or int(4 * res.length_bars * 0.85)
    for k in range(n_beats):
        c = int(round(res.window_n - (4 * res.length_bars - k) * beat_n))
        lo = max(0, c - half)
        seg = e[lo:c + half]
        around = e[max(0, c - int(beat_n / 2)):c + int(beat_n / 2)].sum()
        assert seg.sum() > 0.8 * around > 0, k
        centroid = lo + float(np.sum(np.arange(len(seg)) * seg) / seg.sum())
        assert abs(centroid - c) <= tol, (k, (centroid - c) / SR)


def _with_bar(cue, bar):
    from dataclasses import replace

    return replace(cue, bar=int(bar))


def test_missing_b_downbeat_keeps_stretch_at_ratio(track_factory, monkeypatch):
    """One missed downbeat in B's lead-in used to make the window a bar too long
    (actual factor 0.77 while ratio 0.96)."""
    a, b = _pair(track_factory, a_kw=dict(bpm=125.0, clicks=True, n_bars=40))
    landing_s = b.entries[0].time
    b.downbeats = np.delete(b.downbeats, 14)  # bar 14 missed by the tracker
    b.entries = [_with_bar(b.entries[0], 15)]  # same landing time, one index earlier
    ctx = PairContext.build(a, b)
    calls = _capture_stretch(monkeypatch)
    res = render_window(make_recipe(length_bars=4, a=flat_lane(fade=(0.875, 1.0))), ctx)
    assert res.length_bars == 4
    assert res.window_n == round(4 * BAR_N)
    assert res.b_landing_s == pytest.approx(landing_s, abs=1 / SR)
    n_src, n_out = calls[0]
    assert n_out == res.window_n
    assert n_src / n_out == pytest.approx(ctx.ratio, abs=1e-3)
    _assert_clicks_on_b_grid(res)


def test_half_rate_b_intro_keeps_stretch_at_ratio(track_factory, monkeypatch):
    """Half-rate beats/downbeats in B's intro used to stretch A over 12 bars for L = 8."""
    a, b = _pair(track_factory, a_kw=dict(bpm=125.0, clicks=True, n_bars=40))
    landing_s = b.entries[0].time  # bar 16
    b.beats = np.concatenate([b.beats[0:48:2], b.beats[48:]])  # bars 0..11 at half rate
    b.downbeats = np.concatenate([b.downbeats[0:12:2], b.downbeats[12:]])
    b.entries = [_with_bar(b.entries[0], 10)]
    assert b.downbeats[10] == pytest.approx(landing_s)
    ctx = PairContext.build(a, b)
    calls = _capture_stretch(monkeypatch)
    res = render_window(make_recipe(length_bars=8, a=flat_lane(fade=(0.875, 1.0))), ctx)
    assert res.length_bars == 8
    assert res.window_n == round(8 * BAR_N)
    assert res.b_start_s == pytest.approx(landing_s - 16.0, abs=1 / SR)
    n_src, n_out = calls[0]
    assert n_src / n_out == pytest.approx(ctx.ratio, abs=1e-3)
    _assert_clicks_on_b_grid(res)


def test_missing_a_beat_keeps_stretch_at_ratio(track_factory, monkeypatch):
    """A's span is L bars at A's tempo from the exit downbeat, not a count of A's beats."""
    a, b = _pair(track_factory, a_kw=dict(bpm=125.0, clicks=True, n_bars=40))
    i = a.exits[0].bar
    k = int(np.argmin(np.abs(a.beats - a.downbeats[i])))
    a.beats = np.delete(a.beats, k + 2)  # the tracker missed a beat right after the exit
    ctx = PairContext.build(a, b)
    calls = _capture_stretch(monkeypatch)
    res = render_window(make_recipe(length_bars=4, a=flat_lane(fade=(0.875, 1.0))), ctx)
    n_src, n_out = calls[0]
    assert n_src / n_out == pytest.approx(ctx.ratio, abs=1e-3)
    assert res.a_start_s == pytest.approx(a.downbeats[i], abs=1 / SR)
    _assert_clicks_on_b_grid(res)


def test_length_reduced_when_lead_in_time_is_short(track_factory, monkeypatch):
    """Spurious downbeats put bar index 16 at 26 s: only 13 bars of B (by tempo) precede the
    landing, so L = 16 does not fit and drops to 8 instead of squeezing 16 bars into 26 s."""
    a, b = _pair(track_factory, a_kw=dict(bpm=125.0, n_bars=40))
    extra = np.array([0.5, 2.5, 4.5])  # three spurious downbeats early in B
    b.downbeats = np.sort(np.concatenate([b.downbeats, extra]))
    b.entries = [_with_bar(b.entries[0], 16)]
    assert b.downbeats[16] == pytest.approx(26.0)
    ctx = PairContext.build(a, b)
    calls = _capture_stretch(monkeypatch)
    res = render_window(make_recipe(length_bars=16), ctx)
    assert res.length_bars == 8
    assert res.window_n == round(8 * BAR_N)
    n_src, n_out = calls[0]
    assert n_src / n_out == pytest.approx(ctx.ratio, abs=1e-3)


def test_lead_in_shorter_than_four_bars_is_zero_padded(track_factory, monkeypatch):
    """Even L = 4 does not fit before a 6 s landing: B's missing start is silence, the
    window keeps its tempo-derived length and A keeps the ratio."""
    a, b = _pair(track_factory, a_kw=dict(bpm=125.0, n_bars=40))
    b.downbeats = np.sort(np.concatenate([b.downbeats, [1.0]]))  # bar 4 is now at 6 s
    b.entries = [_with_bar(b.entries[0], 4)]
    assert b.downbeats[4] == pytest.approx(6.0)
    ctx = PairContext.build(a, b)
    calls = _capture_stretch(monkeypatch)
    res = render_window(make_recipe(length_bars=8, b=flat_lane(fade=(0.0, 0.125))), ctx)
    assert res.length_bars == 4
    assert res.window_n == round(4 * BAR_N)
    assert res.b_start_s == pytest.approx(-2.0, abs=1 / SR)
    assert res.b_landing_s == pytest.approx(6.0, abs=1 / SR)
    n_src, n_out = calls[0]
    assert n_src / n_out == pytest.approx(ctx.ratio, abs=1e-3)
    pad = round(2.0 * SR)
    for lane in LANES:
        assert np.max(np.abs(res.b_lanes[lane][:pad])) == 0.0
        # after the pad it is B from its very first sample
        np.testing.assert_array_equal(res.b_lanes[lane][res.window_n - 100:res.window_n],
                                      ctx.b_lanes[lane][round(6.0 * SR) - 100:round(6.0 * SR)])
