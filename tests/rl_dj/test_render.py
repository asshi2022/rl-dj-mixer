import numpy as np
import pytest

from highlights_detector.rl_dj import render as render_mod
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
    """B in the window is B's own audio from downbeat j-L to downbeat j."""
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


def test_stretched_a_is_cached(track_factory):
    a, b = _pair(track_factory, a_kw=dict(bpm=125.0, n_bars=40))
    ctx = PairContext.build(a, b)
    r1 = render_window(make_recipe(length_bars=4), ctx)
    calls = []
    orig = render_mod.stretch_to_length
    render_mod.stretch_to_length = lambda *args, **kw: calls.append(1) or orig(*args, **kw)
    try:
        r2 = render_window(make_recipe(length_bars=4, a=flat_lane(eq=EQ)), ctx)
    finally:
        render_mod.stretch_to_length = orig
    assert calls == []
    assert len(r1.mix) == len(r2.mix)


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
    """Two entries with different lead-in lengths reuse the same exit without mixing up A."""
    a, b = _pair(track_factory, b_kw=dict(entries=(16, 24)))
    b.downbeats[12] -= 0.1  # entry 0's 4-bar lead-in is 0.1 s longer than entry 1's
    ctx = PairContext.build(a, b)
    r0 = render_window(make_recipe(entry_choice=0), ctx)
    r1 = render_window(make_recipe(entry_choice=1), ctx)
    assert r0.window_n - r1.window_n == round(0.1 * SR)
    for res in (r0, r1):
        assert len(res.mix) == res.window_n + res.post_n
        for lane in LANES:
            assert len(res.a_lanes[lane]) == len(res.mix)
