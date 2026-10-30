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
    a, b = _pair(track_factory, a_kw=dict(bpm=122.0, clicks=True, n_bars=40))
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
    a, b = _pair(track_factory, a_kw=dict(bpm=122.0, n_bars=40))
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


# --------------------------------------------------------------------------- local, precise tempo
# Real grids come from beat_this's 20 ms frames: the spans must use a precise local tempo
# (least-squares over the window's beats), not 60 / median(IBI).

FRAME_S = 0.02


def _quantise_grid(t, offset=0.0):
    """Beat/downbeat times as beat_this reports them (20 ms frames); bpm from those beats."""
    from dataclasses import replace

    from highlights_detector.rl_dj.beatgrid import _bpm_from_beats

    true_beats = t.beats.copy()
    t.beats = np.round((t.beats + offset) / FRAME_S) * FRAME_S - offset
    t.downbeats = np.round((t.downbeats + offset) / FRAME_S) * FRAME_S - offset
    t.bpm = _bpm_from_beats(t.beats)
    t.entries = [replace(c, time=float(t.downbeats[c.bar])) for c in t.entries]
    t.exits = [replace(c, time=float(t.downbeats[c.bar])) for c in t.exits]
    return true_beats


def _quantised_pair(track_factory, sr=SR):
    a = track_factory(name="a", sr=sr, bpm=86.0, clicks=True, n_bars=48, exits=(24,))
    b = track_factory(name="b", sr=sr, bpm=87.0, n_bars=48, entries=(24,),
                      freqs={"vocals": 330.0, "drums": 98.0, "bass": 70.0, "other": 440.0})
    return a, b, _quantise_grid(a, 0.007), _quantise_grid(b, 0.013)


def test_quantised_grids_put_a_beats_on_b_beats_across_16_bars(track_factory, monkeypatch):
    """True tempos 86 -> 87 BPM, grids on 20 ms frames: every A beat mapped through the
    render's spans lands within 25 ms of a true B beat over the whole 16-bar window."""
    a, b, a_true, b_true = _quantised_pair(track_factory)
    ctx = PairContext.build(a, b)
    assert ctx.beatmatched
    calls = _capture_stretch(monkeypatch)
    res = render_window(make_recipe(length_bars=16), ctx)
    assert res.length_bars == 16 and res.beatmatched
    n_src, n_out = calls[0]
    assert n_out == res.window_n
    src = (a_true - res.a_start_s) * SR
    a_out = src[(src > -0.05 * SR) & (src < n_src - 0.05 * SR)] * n_out / n_src
    b_win = (b_true - res.b_start_s) * SR
    off = np.array([p - b_win[np.argmin(np.abs(b_win - p))] for p in a_out]) / SR
    assert len(off) >= 60
    assert np.max(np.abs(off)) <= 0.025, np.round(off * 1000)
    assert res.a_src_n == n_src
    assert res.stretch == pytest.approx(n_src / n_out, abs=1e-4)


@needs_rb
def test_quantised_grids_keep_rendered_a_clicks_on_b_beats(track_factory):
    """The same pair rendered at final quality: A's clicks within 25 ms of B's true beats."""
    a, b, _a_true, b_true = _quantised_pair(track_factory)
    ctx = PairContext.build(a, b, quality="final")
    res = render_window(make_recipe(length_bars=16, a=flat_lane(fade=(0.875, 1.0))), ctx)
    assert res.length_bars == 16
    e = np.square(res.a_lanes["drums"][: res.window_n].astype(np.float64))
    beat_n = SR * 60.0 / 87.0
    half = int(beat_n / 4)
    b_win = (b_true - res.b_start_s) * SR
    b_win = b_win[(b_win > half) & (b_win < 0.85 * res.window_n)]
    assert len(b_win) >= 50
    for c in b_win:
        c = int(round(c))
        seg = e[c - half:c + half]
        assert seg.sum() > 0, c
        centroid = c - half + float(np.sum(np.arange(len(seg)) * seg) / seg.sum())
        assert abs(centroid - c) <= 0.025 * SR, (c / SR, (centroid - c) / SR)


def test_render_falls_back_when_local_stretch_exceeds_max(track_factory, monkeypatch):
    """Global tempos 112.15 -> 120 BPM (ratio 1.07) are beat-matchable, but A really plays
    at 110 BPM around the exit (1.9 % off its global tempo, so the local tempo is used):
    the actual factor 1.091 > 1 + MAX_STRETCH -> this render takes the fallback path."""
    a, b = _pair(track_factory, a_kw=dict(bpm=110.0, n_bars=40))
    a.bpm = 112.15
    ctx = PairContext.build(a, b)
    assert ctx.beatmatched  # the global pre-check (prescore / UI) still says beat-matchable
    calls = _capture_stretch(monkeypatch)
    rec = make_recipe(length_bars=8)
    res = render_window(rec, ctx)
    assert not res.beatmatched
    assert res.length_bars == render_mod.FALLBACK_BARS
    assert render_mod.window_length(rec, a, b) == res.length_bars
    assert calls == []  # A is unstretched
    assert res.a_src_n == res.window_n
    assert res.stretch == 1.0


def test_vocal_rule_uses_the_actual_stretch(track_factory):
    """Global ratio 1.02 (vocal allowed) but A's local tempo gives an actual 4 % stretch."""
    a = track_factory(name="a", bpm=98.0, n_bars=40)
    a.bpm = 100.0
    b = track_factory(name="b", bpm=102.0, n_bars=40, freqs={"vocals": 330.0})
    ctx = PairContext.build(a, b)
    assert abs(ctx.ratio - 1) <= render_mod.VOCAL_STRETCH_LIMIT
    res = render_window(make_recipe(length_bars=4, a=flat_lane(fade=(0.0, 1.0))), ctx)
    assert res.beatmatched
    assert res.stretch == pytest.approx(102.0 / 98.0, abs=1e-3)
    one_bar = res.window_n // res.length_bars
    assert np.max(np.abs(res.a_lanes["vocals"][one_bar + 2:])) == 0.0


def test_local_tempo_far_from_global_is_irregular(track_factory, monkeypatch):
    """A local tempo more than 3 % off the global one is not a constant-tempo span: no L
    is regular, so the render takes the fallback path (A unstretched)."""
    a, b = _pair(track_factory, a_kw=dict(bpm=125.0, n_bars=40))
    i = a.exits[0].bar
    after = a.beats >= a.downbeats[i] - 1e-6
    a.beats = np.concatenate([a.beats[~after], a.downbeats[i] + (a.beats[after] - a.downbeats[i]) * 1.05])
    ctx = PairContext.build(a, b)
    assert ctx.beatmatched
    calls = _capture_stretch(monkeypatch)
    res = render_window(make_recipe(length_bars=4), ctx)
    assert not res.beatmatched
    assert calls == []


def _jitter(beats, mask, amount):
    """Alternately push the masked beats early / late by ``amount`` seconds."""
    out = beats.copy()
    k = np.flatnonzero(mask)
    out[k] += amount * np.where(np.arange(len(k)) % 2 == 0, 1.0, -1.0)
    return out


def test_irregular_b_lead_in_falls_back(track_factory, monkeypatch):
    """B's beats jitter +-15 % IBI everywhere before the landing: not a constant-tempo
    lead-in at any L, so the render takes the fallback path."""
    a, b = _pair(track_factory, a_kw=dict(bpm=122.0, n_bars=40))
    landing = b.entries[0].time
    b.beats = _jitter(b.beats, b.beats < landing - 1e-6, 0.0375)
    ctx = PairContext.build(a, b)
    assert ctx.beatmatched
    calls = _capture_stretch(monkeypatch)
    res = render_window(make_recipe(length_bars=16), ctx)
    assert not res.beatmatched
    assert res.length_bars == render_mod.FALLBACK_BARS
    assert calls == []


def test_irregular_lead_in_far_from_the_landing_shortens_l(track_factory, monkeypatch):
    """B's beats are irregular only more than 8 bars before the landing: L = 16 is not a
    constant-tempo span, L = 8 is -- the next smaller L is used, still beat-matched."""
    a, b = _pair(track_factory, a_kw=dict(bpm=122.0, n_bars=40))
    landing = b.entries[0].time  # 32 s, 2 s bars
    b.beats = _jitter(b.beats, b.beats < landing - 16.0 - 0.1, 0.06)
    ctx = PairContext.build(a, b)
    rec = make_recipe(length_bars=16)
    res = render_window(rec, ctx)
    assert res.beatmatched
    assert res.length_bars == 8
    assert render_mod.window_length(rec, a, b) == 8


def test_length_chosen_with_the_local_bar(track_factory):
    """B's global tempo says 121 BPM (16 bars = 31.7 s fit before a 32.34 s landing) but
    its lead-in really plays at 117.6 BPM (16 bars = 32.64 s): L = 16 would start before
    B's beginning, so L = 8 is used."""
    a = track_factory(name="a", bpm=119.5, n_bars=40)  # within LONG_STRETCH_LIMIT of 117.6
    b = track_factory(name="b", bpm=60.0 / 0.51, n_bars=32, entries=(16,))
    b.bpm = 121.0
    b.beats = b.beats[1:] - 0.3
    b.downbeats = b.downbeats[1:] - 0.3
    from dataclasses import replace
    b.entries = [replace(b.entries[0], bar=15, time=float(b.downbeats[15]))]
    assert b.downbeats[15] == pytest.approx(32.34)
    res = render_window(make_recipe(length_bars=16), PairContext.build(a, b))
    assert res.beatmatched
    assert res.length_bars == 8
    assert res.b_start_s >= 0.0


def test_anchor_jitter_is_absorbed_by_the_local_beat_line(track_factory, monkeypatch):
    """beat_this puts B's landing downbeat one frame (20 ms) early and A's exit downbeat one
    frame late, on top of the 20 ms quantisation: A's source start is taken from the local
    least-squares beat lines, so A's beats still fall within 12 ms of B's true beats."""
    a, b, a_true, b_true = _quantised_pair(track_factory)
    k_b = int(np.argmin(np.abs(b.beats - b.downbeats[24])))
    k_a = int(np.argmin(np.abs(a.beats - a.downbeats[24])))
    b.beats[k_b] -= FRAME_S
    b.downbeats[24] -= FRAME_S
    a.beats[k_a] += FRAME_S
    a.downbeats[24] += FRAME_S
    ctx = PairContext.build(a, b)
    calls = _capture_stretch(monkeypatch)
    res = render_window(make_recipe(length_bars=8), ctx)
    assert res.beatmatched
    assert res.b_landing_s == pytest.approx(b.downbeats[24], abs=1 / SR)  # B's anchor stays
    n_src, n_out = calls[0]
    src = (a_true - res.a_start_s) * SR
    a_out = src[(src > -0.05 * SR) & (src < n_src - 0.05 * SR)] * n_out / n_src
    b_win = (b_true - res.b_start_s) * SR
    off = np.array([p - b_win[np.argmin(np.abs(b_win - p))] for p in a_out]) / SR
    assert len(off) >= 28
    assert np.max(np.abs(off)) <= 0.012, np.round(off * 1000)


def test_grid_offsets_reported(track_factory):
    """The render measures A's beats mapped into the window against B's beats: a clean
    quantised pair is a few ms off; the fallback path reports NaN (not beat-matched)."""
    a, b, _a_true, _b_true = _quantised_pair(track_factory)
    res = render_window(make_recipe(length_bars=16), PairContext.build(a, b))
    assert res.beatmatched
    assert 0.0 <= res.grid_offset_ms <= 12.0
    assert res.grid_offset_ms <= res.grid_offset_p90_ms <= 25.0
    a2 = track_factory(name="a2", bpm=85.7)
    b2 = track_factory(name="b2", bpm=142.9, n_bars=40)
    fb = render_window(make_recipe(length_bars=4), PairContext.build(a2, b2))
    assert not fb.beatmatched
    assert np.isnan(fb.grid_offset_ms) and np.isnan(fb.grid_offset_p90_ms)


def test_grid_offsets_see_a_misaligned_anchor(track_factory, monkeypatch):
    """A's source start 120 ms late (simulated by moving a_shift): the measured offsets
    show it (median ~120 ms)."""
    a, b, _a_true, _b_true = _quantised_pair(track_factory)
    orig = render_mod.plan_spans

    def late(*args, **kw):
        from dataclasses import replace
        sp = orig(*args, **kw)
        return replace(sp, a_shift=sp.a_shift + 0.12)

    monkeypatch.setattr(render_mod, "plan_spans", late)
    res = render_window(make_recipe(length_bars=8), PairContext.build(a, b))
    assert res.grid_offset_ms == pytest.approx(120.0 / 1.0116, abs=15.0)


def test_double_time_tracked_span_is_regular(track_factory, monkeypatch):
    """092548-like: beat_this tracks A's source span double-time (extra beats halfway).
    That is still a constant-tempo span: beat-matched, A's span is L bars at A's tempo."""
    a, b = _pair(track_factory, a_kw=dict(bpm=122.0, n_bars=40))
    i = a.exits[0].bar
    after = a.beats[a.beats >= a.downbeats[i] - 1e-6]
    a.beats = np.sort(np.concatenate([a.beats, after[:-1] + 30.0 / 122.0]))
    ctx = PairContext.build(a, b)
    calls = _capture_stretch(monkeypatch)
    res = render_window(make_recipe(length_bars=8), ctx)
    assert res.beatmatched and res.length_bars == 8
    n_src, n_out = calls[0]
    assert n_src / n_out == pytest.approx(ctx.ratio, abs=1e-3)


def test_grid_offsets_with_half_tempo_fold(track_factory):
    """m = 0.5 (A 140 BPM into B 70 BPM): every 2nd A beat falls between B's beats by
    design; with perfectly aligned grids the offsets are ~0 and nothing is flagged."""
    from scripts.batch_stitch import grid_flag

    a = track_factory(name="a", bpm=140.0, n_bars=40, exits=(24,))
    b = track_factory(name="b", bpm=70.0, n_bars=24, entries=(16,))
    ctx = PairContext.build(a, b)
    assert ctx.m == 0.5
    res = render_window(make_recipe(length_bars=4), ctx)
    assert res.beatmatched
    assert res.grid_offset_ms == pytest.approx(0.0, abs=1.0)
    assert res.grid_offset_p90_ms == pytest.approx(0.0, abs=1.0)
    row = {"beatmatched": True, "grid_offset_ms": res.grid_offset_ms,
           "grid_offset_p90_ms": res.grid_offset_p90_ms}
    assert grid_flag(row) == ""


# --------------------------------------------------------------------------- short stretched part
# Listening checkpoint #2: A must not be heard slowed down long before the transition. A is
# stretched only while B is audible (bars where every B lane is still silent are A's own
# audio), and an audible stretch (> LONG_STRETCH_LIMIT) lasts at most LENGTH_CHOICES[0] bars.


def test_a_plays_unstretched_until_b_enters(track_factory):
    a = track_factory(name="a", bpm=118.0)
    b = track_factory(name="b", bpm=120.0, freqs={"vocals": 330.0})
    ctx = PairContext.build(a, b)
    res = render_window(make_recipe(length_bars=8, b=flat_lane(fade=(0.5, 1.0))), ctx)
    assert res.beatmatched
    assert res.length_bars == 4  # the 4 bars before B enters are A's original audio
    exit_s = float(a.downbeats[a.exits[0].bar])
    assert res.a_start_s == pytest.approx(exit_s + 4 * 4 * 60.0 / 118.0, abs=0.002)
    landing_s = float(b.downbeats[b.entries[0].bar])
    assert res.b_start_s == pytest.approx(landing_s - 4 * 2.0, abs=0.002)
    assert res.stretch == pytest.approx(120.0 / 118.0, abs=1e-3)
    # B is the same as a 4-bar window with B fading in from its first sample
    ref = render_window(make_recipe(length_bars=4, b=flat_lane(fade=(0.0, 1.0))), ctx)
    for lane in LANES:
        np.testing.assert_allclose(res.b_lanes[lane], ref.b_lanes[lane], atol=1e-6)


def test_trim_counts_the_earliest_b_lane(track_factory):
    a = track_factory(name="a", bpm=118.0)
    b = track_factory(name="b", bpm=120.0)
    b_lanes = {l: flat_lane(fade=(0.75, 1.0)) for l in LANES}
    b_lanes["bass"] = flat_lane(fade=(0.25, 1.0))  # bass enters after 2 of 8 bars
    res = render_window(make_recipe(length_bars=8, b=b_lanes), PairContext.build(a, b))
    assert res.length_bars == 6


def test_a_lane_gone_before_b_enters_fades_over_a_bar(track_factory):
    """An A lane whose fade ended in the trimmed bars now fades out over one bar from B's
    entry instead of being cut on a sample."""
    a = track_factory(name="a", bpm=118.0)
    b = track_factory(name="b", bpm=120.0)
    res = render_window(make_recipe(length_bars=8, a=flat_lane(fade=(0.0, 0.25)),
                                    b=flat_lane(fade=(0.5, 1.0))), PairContext.build(a, b))
    assert res.length_bars == 4
    one_bar = res.window_n // 4
    y = np.abs(res.a_lanes["other"])
    assert np.max(y[:one_bar // 4]) > 0.05
    assert np.max(y[one_bar // 2: 3 * one_bar // 4]) > 0.0
    assert np.max(y[one_bar + 2:]) == 0.0


def test_audible_stretch_lasts_at_most_four_bars(track_factory):
    # 5 % stretch: beat-matchable, audible over a long window
    a = track_factory(name="a", bpm=100.0)
    b = track_factory(name="b", bpm=95.0, n_bars=40, entries=(24,))
    ctx = PairContext.build(a, b)
    assert ctx.beatmatched and abs(ctx.ratio - 1) > render_mod.LONG_STRETCH_LIMIT
    res = render_window(make_recipe(length_bars=16), ctx)
    assert res.beatmatched and res.length_bars == 4
    assert render_mod.window_length(make_recipe(length_bars=16), a, b) == 4
    # B silent for 12 of 16 bars: the 4 stretched bars are allowed as they are
    late = render_window(make_recipe(length_bars=16, b=flat_lane(fade=(0.75, 1.0))), ctx)
    assert late.beatmatched and late.length_bars == 4
    exit_s = float(a.downbeats[a.exits[0].bar])
    assert late.a_start_s == pytest.approx(exit_s + 12 * 4 * 0.6, abs=0.002)


def test_inaudible_stretch_keeps_a_long_window(track_factory):
    a = track_factory(name="a", bpm=118.0)
    b = track_factory(name="b", bpm=120.0)
    res = render_window(make_recipe(length_bars=16), PairContext.build(a, b))
    assert res.beatmatched and res.length_bars == 16


def test_trim_keeps_a_four_bar_window(track_factory):
    """B silent for 7 of 8 bars: 4 bars remain (a 1-bar blend would be a cut)."""
    a = track_factory(name="a", bpm=118.0)
    b = track_factory(name="b", bpm=120.0)
    ctx = PairContext.build(a, b)
    res = render_window(make_recipe(length_bars=8, b=flat_lane(fade=(0.875, 1.0))), ctx)
    assert res.length_bars == 4
    four = render_window(make_recipe(length_bars=4, b=flat_lane(fade=(0.75, 1.0))), ctx)
    for lane in LANES:  # B enters 1 bar before the landing either way
        np.testing.assert_allclose(res.b_lanes[lane], four.b_lanes[lane], atol=1e-6)


@pytest.mark.parametrize("a_bpm, b_bpm, a_bars, exit_bar", [
    (118.0, 120.0, 32, 16),  # m = 1
    (238.0, 120.0, 64, 32),  # m = 0.5: A's bar is half a window bar
    (59.5, 120.0, 16, 4),    # m = 2: 3 lead bars are 1.5 bars of A
])
def test_trimmed_a_beats_stay_on_b_grid(track_factory, a_bpm, b_bpm, a_bars, exit_bar):
    a = track_factory(name="a", bpm=a_bpm, n_bars=a_bars, entries=(exit_bar,),
                      exits=(exit_bar,), clicks=True)
    b = track_factory(name="b", bpm=b_bpm, n_bars=40, entries=(24,), clicks=True)
    ctx = PairContext.build(a, b)
    lane = {"drums": flat_lane(fade=(0.875, 1.0))}  # A's clicks audible to the end
    res = render_window(make_recipe(length_bars=16, a=lane, b=flat_lane(fade=(0.75, 1.0))), ctx)
    assert res.beatmatched and res.length_bars == 4
    lead_s = res.a_start_s - float(a.downbeats[exit_bar])  # 12 window bars of A
    assert lead_s == pytest.approx(12 * 4 * 60.0 / a_bpm / ctx.m, abs=0.002)
    assert res.grid_offset_ms < 2.0 and res.grid_offset_p90_ms < 2.0
    if ctx.m == 1.0:  # one A click per B beat (folded tempos click at half or double rate)
        _assert_clicks_on_b_grid(res)
