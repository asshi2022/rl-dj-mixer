import numpy as np
import pytest

from highlights_detector.rl_dj import stitch as stitch_mod
from highlights_detector.rl_dj.pitch import pitch_available
from highlights_detector.rl_dj.render import PairContext, render_window
from highlights_detector.rl_dj.stitch import FINAL_SR, StitchResult, render_stitch
from tests.rl_dj.conftest import flat_lane, make_recipe

needs_rb = pytest.mark.skipif(not pitch_available(), reason="rubberband not installed")
SEAM_S = 0.005
B_FREQS = {"vocals": 330.0, "drums": 98.0, "bass": 70.0, "other": 440.0}


def _pair(track_factory, a_bpm=120.0, b_bpm=120.0):
    a = track_factory(name="a", bpm=a_bpm)
    b = track_factory(name="b", bpm=b_bpm, freqs=B_FREQS)
    return a, b


def _final_window(recipe, a, b):
    """The window render_stitch places, rendered the same way (for expected offsets)."""
    return render_window(recipe, PairContext.build(a, b, sr=FINAL_SR, mono=False,
                                                   quality="final"))


def _expected_len(res, b):
    a_exit_n = round(res.a_start_s * FINAL_SR)
    b_land_n = round(res.b_landing_s * FINAL_SR)
    len_b = round(b.duration * FINAL_SR)
    return a_exit_n + res.window_n + (len_b - b_land_n)


@pytest.mark.parametrize("a_bpm", [120.0, 125.0])  # 125 -> A is time-stretched
def test_output_length_formula(track_factory, a_bpm):
    a, b = _pair(track_factory, a_bpm=a_bpm)
    recipe = make_recipe(length_bars=4)
    audio, markers = render_stitch(recipe, a, b)
    res = _final_window(recipe, a, b)
    assert audio.ndim == 2 and audio.shape[1] == 2
    assert audio.dtype == np.float32
    assert abs(len(audio) - _expected_len(res, b)) <= 2
    assert markers["sr"] == FINAL_SR
    assert markers["a_exit_s"] == pytest.approx(res.a_start_s)
    assert markers["b_landing_s"] == pytest.approx(res.b_landing_s)


def _seam_jumps(audio, seams_n, sr):
    d = np.max(np.abs(np.diff(audio, axis=0)), axis=1)
    half = int(round(SEAM_S * sr))
    mask = np.ones(len(d), bool)
    mask[:2 * half] = mask[-2 * half:] = False  # the file's own start/end are not seams
    near = []
    for s in seams_n:
        lo, hi = max(0, s - half), min(len(d), s + half)
        near.append(float(np.max(d[lo:hi])))
        mask[lo:hi] = False
    return near, float(np.max(d[mask]))


@pytest.mark.parametrize("a_bpm", [120.0, 125.0])
def test_no_clicks_at_seams(track_factory, a_bpm):
    a, b = _pair(track_factory, a_bpm=a_bpm)
    # A at full gain into the window, B at full gain at the landing: the seams are joins of
    # two loud continuous signals, the worst case for a click
    recipe = make_recipe(length_bars=4, a=flat_lane(fade=(0.5, 1.0)),
                         b=flat_lane(fade=(0.0, 0.5)))
    audio, m = render_stitch(recipe, a, b)
    seams = [round(m["out_start_s"] * FINAL_SR), round(m["out_landing_s"] * FINAL_SR)]
    near, elsewhere = _seam_jumps(audio, seams, FINAL_SR)
    assert elsewhere > 0
    for jump in near:
        assert jump <= 2.0 * elsewhere


def test_hard_join_would_click(track_factory):
    """Sanity check of the click test: butting A against B without a crossfade fails it."""
    a, b = _pair(track_factory)
    recipe = make_recipe(length_bars=4)
    res = _final_window(recipe, a, b)
    a_exit_n = round(res.a_start_s * FINAL_SR)
    from highlights_detector.rl_dj.track_analysis import load_mix

    a_orig = load_mix(a, FINAL_SR, False)[:a_exit_n]
    b_orig = load_mix(b, FINAL_SR, False)
    # B's lead-in begins out of phase with A's tones: a hard cut jumps
    hard = np.concatenate([a_orig, b_orig[a_exit_n + 37:]])
    near, elsewhere = _seam_jumps(hard, [a_exit_n], FINAL_SR)
    assert near[0] > 2.0 * elsewhere


def test_markers_consistent(track_factory):
    a, b = _pair(track_factory)
    recipe = make_recipe(length_bars=8)
    audio, m = render_stitch(recipe, a, b)
    res = _final_window(recipe, a, b)
    assert m["out_landing_s"] - m["out_start_s"] == pytest.approx(res.window_n / FINAL_SR,
                                                                  abs=1e-3)
    assert m["out_start_s"] == pytest.approx(res.a_start_s, abs=1e-3)  # A plays from 0
    assert m["out_landing_s"] <= len(audio) / FINAL_SR


def test_preview_span_is_short(track_factory):
    a, b = _pair(track_factory)
    recipe = make_recipe(length_bars=4)
    full, _ = render_stitch(recipe, a, b)
    ctx_bars = 4
    prev, m = render_stitch(recipe, a, b, span="preview", context_bars=ctx_bars)
    res = _final_window(recipe, a, b)
    bar = res.bar_n
    assert prev.shape[1] == 2
    assert abs(len(prev) - (2 * ctx_bars * bar + res.window_n)) <= bar
    assert len(prev) < len(full)
    # markers are relative to the preview
    assert m["out_start_s"] == pytest.approx(ctx_bars * bar / FINAL_SR, abs=1e-3)
    assert m["out_landing_s"] - m["out_start_s"] == pytest.approx(res.window_n / FINAL_SR,
                                                                  abs=1e-3)


def test_preview_clamped_near_track_start(track_factory):
    a = track_factory(name="a", exits=(8,))
    b = track_factory(name="b", freqs=B_FREQS)
    prev, m = render_stitch(make_recipe(length_bars=4), a, b, span="preview",
                            context_bars=16)  # more context than A has before the exit
    assert m["out_start_s"] == pytest.approx(a.downbeats[8], abs=1e-3)
    assert np.all(np.isfinite(prev))


@pytest.mark.parametrize("span", ["full", "preview"])
def test_output_peak_limited(track_factory, span):
    a = track_factory(name="a", amp=0.6)  # 4 lanes x 0.6 -> raw peak ~2.4
    b = track_factory(name="b", freqs=B_FREQS, amp=0.6)
    audio, m = render_stitch(make_recipe(length_bars=4), a, b, span=span, context_bars=4)
    peak = float(np.max(np.abs(audio)))
    assert peak <= stitch_mod.LIMIT_CEILING
    assert peak > 0.9  # limited to the ceiling, not scaled far below it
    assert m["raw_peak"] > 2.0 and m["limit_max_db"] < -6.0 and m["limit_active_ms"] > 0


# --------------------------------------------------------------------------- limiter


def _stereo_tone(n_s=10.0, amp=0.5, f=440.0, sr=FINAL_SR):
    t = np.arange(int(n_s * sr)) / sr
    y = (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)
    return np.stack([y, 0.8 * y], axis=1)


def test_limiter_passes_quiet_material_through():
    y = _stereo_tone(amp=0.97)
    out, stats = stitch_mod.limit_peaks(y, FINAL_SR)
    np.testing.assert_allclose(out, y, atol=1e-6)
    assert stats["limit_active_ms"] == 0.0 and stats["limit_max_db"] == 0.0


def test_limiter_catches_a_single_spike_transparently():
    y = _stereo_tone(amp=0.5)
    i = len(y) // 2
    y[i, 1] = 1.67  # one pitch-shift-like over, on one channel only
    out, stats = stitch_mod.limit_peaks(y, FINAL_SR)
    assert out.shape == y.shape and out.dtype == np.float32
    assert float(np.max(np.abs(out))) <= stitch_mod.LIMIT_CEILING
    rms = lambda z: np.sqrt(np.mean(np.square(z, dtype=np.float64)))
    assert abs(20 * np.log10(rms(out) / rms(y))) < 0.1
    # linked: the other channel dips with it; the gain ramps down ahead of the spike
    look = int(round(stitch_mod.LIMIT_LOOKAHEAD_S * FINAL_SR))
    assert abs(out[i, 0]) < abs(y[i, 0]) or y[i, 0] == 0.0
    np.testing.assert_allclose(out[: i - 2 * look - 50], y[: i - 2 * look - 50], atol=1e-6)
    # released after ~release time: far after the spike the tone is untouched again
    rel = int(round(10 * stitch_mod.LIMIT_RELEASE_S * FINAL_SR))
    np.testing.assert_allclose(out[i + rel:], y[i + rel:], atol=1e-3)
    assert stats["limit_max_db"] == pytest.approx(20 * np.log10(0.98 / 1.67), abs=0.05)
    assert 0 < stats["limit_active_ms"] < 1000


def test_limiter_gain_is_smooth():
    """No gain steps: the gain change per sample stays small (no clicks from the limiter)."""
    y = _stereo_tone(amp=0.5)
    y[len(y) // 2] = 1.67
    out, _ = stitch_mod.limit_peaks(y, FINAL_SR)
    g = out[:, 0].astype(np.float64)
    ref = y[:, 0].astype(np.float64)
    mask = np.abs(ref) > 0.1
    gain = np.where(mask, g / np.where(mask, ref, 1.0), np.nan)
    steps = np.abs(np.diff(gain))
    look = int(round(stitch_mod.LIMIT_LOOKAHEAD_S * FINAL_SR))
    assert np.nanmax(steps) < 2.0 * (1 - 0.98 / 1.67) / look


def test_quiet_output_not_boosted(track_factory):
    a = track_factory(name="a", amp=0.02)
    b = track_factory(name="b", freqs=B_FREQS, amp=0.02)
    audio, _ = render_stitch(make_recipe(length_bars=4), a, b)
    assert float(np.max(np.abs(audio))) < 0.2  # attenuation only


def test_original_audio_outside_window(track_factory):
    """Before the transition the output is A's original file; after it, B's."""
    from highlights_detector.rl_dj.track_analysis import load_mix

    a, b = _pair(track_factory)
    recipe = make_recipe(length_bars=4)
    audio, m = render_stitch(recipe, a, b)
    res = _final_window(recipe, a, b)
    a_orig = load_mix(a, FINAL_SR, False)
    b_orig = load_mix(b, FINAL_SR, False)
    a_exit_n = round(res.a_start_s * FINAL_SR)
    b_land_n = round(res.b_landing_s * FINAL_SR)
    scale = float(np.max(np.abs(audio[: a_exit_n]))) / float(np.max(np.abs(a_orig[: a_exit_n])))
    np.testing.assert_allclose(audio[1000:a_exit_n - 1000], scale * a_orig[1000:a_exit_n - 1000],
                               atol=1e-4)
    out_land = round(m["out_landing_s"] * FINAL_SR)
    xf = int(round(stitch_mod.SEAM_S * FINAL_SR))
    np.testing.assert_allclose(audio[out_land + xf: out_land + xf + 44100],
                               scale * b_orig[b_land_n + xf: b_land_n + xf + 44100], atol=1e-4)


def test_key_shift_forced_to_zero_without_rubberband(track_factory, monkeypatch):
    a, b = _pair(track_factory)
    monkeypatch.setattr(stitch_mod, "pitch_available", lambda: False)
    audio, m = render_stitch(make_recipe(length_bars=4, key_shift=1), a, b)
    assert m["key_shift"] == 0
    assert abs(len(audio) - _expected_len(_final_window(make_recipe(length_bars=4), a, b), b)) <= 2


def _peak_hz(y, sr):
    spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    return float(np.fft.rfftfreq(len(y), 1.0 / sr)[int(np.argmax(spec))])


@needs_rb
def test_key_shift_applies_to_b_tail(track_factory):
    a = track_factory(name="a", freqs={"vocals": None, "drums": None, "bass": None,
                                       "other": None})
    b = track_factory(name="b", freqs={"vocals": 440.0, "drums": None, "bass": None,
                                       "other": None}, amp=0.3)
    recipe = make_recipe(length_bars=4, key_shift=1)
    audio, m = render_stitch(recipe, a, b)
    res = _final_window(make_recipe(length_bars=4), a, b)
    assert m["key_shift"] == 1
    assert abs(len(audio) - _expected_len(res, b)) <= 2
    land = round(m["out_landing_s"] * FINAL_SR)
    tail = audio[land + 4410: land + 4410 + 16384, 0]
    assert _peak_hz(tail, FINAL_SR) == pytest.approx(440.0 * 2 ** (1 / 12), abs=4.0)
    near, elsewhere = _seam_jumps(audio, [land], FINAL_SR)
    assert near[0] <= 2.0 * elsewhere


def test_stitch_tracks_orchestrates(track_factory, monkeypatch):
    a, b = _pair(track_factory)
    by_path = {a.path: a, b.path: b}
    monkeypatch.setattr(stitch_mod, "analyze_track", lambda path, **kw: by_path[path])
    calls = []
    res = stitch_mod.stitch_tracks(a.path, b.path, n_samples=3, seed=0,
                                   progress=lambda f, t: calls.append((f, t)))
    assert isinstance(res, StitchResult)
    assert res.sr == FINAL_SR and res.audio.shape[1] == 2
    assert res.a is a and res.b is b
    assert res.window.sr == 22050  # the search-rate window, for the zoom plot
    assert 1 <= len(res.top) <= 3
    assert res.pitch_enabled == pitch_available()
    assert res.out_landing_s > res.out_start_s
    assert float(np.max(np.abs(res.audio))) <= 0.98
    fracs = [f for f, _ in calls]
    assert fracs == sorted(fracs) and fracs[-1] == pytest.approx(1.0)
    texts = " | ".join(t for _, t in calls)
    for want in ("Separating/analysing A", "Separating/analysing B", "Searching", "Rendering"):
        assert want in texts
    search_fracs = [f for f, t in calls if t.startswith("Searching")]
    assert min(search_fracs) >= 0.5 and max(search_fracs) <= 0.9
    # the final render places the transition where the search-rate window did
    assert abs(res.a_exit_s - res.window.a_start_s) <= 1.0 / 22050
    assert res.length_bars == res.window.length_bars


def test_cli_writes_file(track_factory, monkeypatch, tmp_path, capsys):
    import soundfile as sf

    a, b = _pair(track_factory)
    by_path = {a.path: a, b.path: b}
    monkeypatch.setattr(stitch_mod, "analyze_track", lambda path, **kw: by_path[path])
    out = tmp_path / "out.wav"
    stitch_mod.main([a.path, b.path, "-o", str(out), "-n", "2", "--seed", "1"])
    data, sr = sf.read(out)
    assert sr == FINAL_SR and data.shape[1] == 2
    text = capsys.readouterr().out
    assert "final_reward" in text and "elapsed" in text and "beatmatched" in text
    assert "level match" in text and "limiter" in text


def _detune_mix(track, offset=0.2):
    """Rewrite the track's original file with a DC offset: stems and original disagree at
    every seam, like Demucs stems vs a real mix, by a step a hard join turns into a click.
    (A pure phase offset is not reliable here: the synthetic seams fall on whole seconds,
    where most test tones cross zero.)"""
    import soundfile as sf

    y, sr = sf.read(track.path, dtype="float32")
    sf.write(track.path, y + np.float32(offset), sr, subtype="FLOAT")


@pytest.mark.parametrize("seam_s, ok", [(None, True), (0.0, False)])
def test_no_clicks_when_stems_differ_from_original(track_factory, monkeypatch, seam_s, ok):
    a, b = _pair(track_factory)
    _detune_mix(a)
    _detune_mix(b)
    if seam_s is not None:  # mutation check: without the crossfade the test must fail
        monkeypatch.setattr(stitch_mod, "SEAM_S", seam_s)
    recipe = make_recipe(length_bars=4, a=flat_lane(fade=(0.5, 1.0)),
                         b=flat_lane(fade=(0.0, 0.5)))
    audio, m = render_stitch(recipe, a, b)
    seams = [round(m["out_start_s"] * FINAL_SR), round(m["out_landing_s"] * FINAL_SR)]
    near, elsewhere = _seam_jumps(audio, seams, FINAL_SR)
    assert all(j <= 2.0 * elsewhere for j in near) == ok
    if not ok:
        assert all(j > 2.0 * elsewhere for j in near)  # both seams would click


# --------------------------------------------------------------------------- seam levels

ONE_A = {"vocals": None, "drums": None, "bass": None, "other": 523.0}
ONE_B = {"vocals": 440.0, "drums": None, "bass": None, "other": None}
# A at full gain into the window, B silent there; A gone and B at full gain at the landing
SEAM_RECIPE = dict(length_bars=4, a=flat_lane(fade=(0.5, 1.0)), b=flat_lane(fade=(0.5, 0.875)))


def _rms(y):
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))


def _db(x, ref):
    return 20.0 * np.log10(x / ref)


def _ms(sr, ms):
    return int(round(ms * sr / 1000.0))


def _seams(m):
    return [round(m["out_start_s"] * FINAL_SR), round(m["out_landing_s"] * FINAL_SR)]


def test_seam_level_on_correlated_material(track_factory):
    """Stems == original on both sides: the crossfade must not bump the level (equal-gain)."""
    a = track_factory(name="a", freqs=ONE_A, amp=0.3)
    b = track_factory(name="b", freqs=ONE_B, amp=0.3)
    audio, m = render_stitch(make_recipe(**SEAM_RECIPE), a, b)
    sr = FINAL_SR
    for s in _seams(m):
        # the seam: +-10 ms around the join plus the rest of the 20 ms crossfade after it
        seam = audio[s - _ms(sr, 10): s + _ms(sr, 30)]
        around = np.concatenate([audio[s - _ms(sr, 110): s - _ms(sr, 10)],
                                 audio[s + _ms(sr, 30): s + _ms(sr, 130)]])
        assert np.max(np.abs(audio[s - _ms(sr, 10): s + _ms(sr, 10)])) \
            <= 1.05 * np.max(np.abs(around))
        assert abs(_db(_rms(seam), _rms(around))) <= 0.5


def _quieten_stems(track, db=-2.0):
    import soundfile as sf

    from highlights_detector.rl_dj.recipe import LANES

    for lane in LANES:
        f = f"{track.stem_dir}/{lane}.wav"
        y, sr = sf.read(f, dtype="float32")
        sf.write(f, y * np.float32(10 ** (db / 20)), sr, subtype="FLOAT")


def test_stems_level_matched_to_original(track_factory):
    """Stems 2 dB quieter than the mix: no level step across either seam (< 0.5 dB)."""
    a = track_factory(name="a", freqs=ONE_A, amp=0.3)
    b = track_factory(name="b", freqs=ONE_B, amp=0.3)
    _quieten_stems(a)
    _quieten_stems(b)
    audio, m = render_stitch(make_recipe(**SEAM_RECIPE), a, b)
    sr = FINAL_SR
    for s in _seams(m):
        before = audio[s - _ms(sr, 120): s - _ms(sr, 20)]
        after = audio[s + _ms(sr, 40): s + _ms(sr, 140)]
        assert abs(_db(_rms(after), _rms(before))) < 0.5


def test_level_match_gain_is_clipped(track_factory):
    a = track_factory(name="a", freqs=ONE_A, amp=0.3)
    b = track_factory(name="b", freqs=ONE_B, amp=0.3)
    _quieten_stems(a, db=-12.0)  # 4x quieter: the gain stops at 1.4
    audio, m = render_stitch(make_recipe(**SEAM_RECIPE), a, b)
    assert m["gain_a"] == pytest.approx(stitch_mod.LEVEL_MATCH_RANGE[1])
    assert m["gain_b"] == pytest.approx(1.0, abs=0.02)


def test_preview_context_in_each_tracks_bars_fallback(track_factory):
    """Far tempos (fallback path): context before the window in A's bars, after in B's."""
    a = track_factory(name="a", bpm=120.0)  # 2.0 s bars
    b = track_factory(name="b", bpm=160.0, freqs=B_FREQS)  # 1.5 s bars
    recipe = make_recipe(length_bars=4)
    ctx_bars = 4
    prev, m = render_stitch(recipe, a, b, span="preview", context_bars=ctx_bars)
    assert m["beatmatched"] is False
    assert m["out_start_s"] == pytest.approx(ctx_bars * 2.0, abs=1e-3)
    assert len(prev) / FINAL_SR - m["out_landing_s"] == pytest.approx(ctx_bars * 1.5, abs=1e-3)


# --------------------------------------------------------------------------- CLI


def test_mmss_rounds_before_splitting():
    assert stitch_mod._mmss(59.9996) == "01:00.000"
    assert stitch_mod._mmss(145.18) == "02:25.180"


def _cli_pair(track_factory, monkeypatch):
    a, b = _pair(track_factory)
    by_path = {a.path: a, b.path: b}
    calls = []

    def fake_analyze(path, **kw):
        calls.append(path)
        return by_path[path]

    monkeypatch.setattr(stitch_mod, "analyze_track", fake_analyze)
    return a, b, calls


def test_cli_writes_mp3(track_factory, monkeypatch, tmp_path):
    import soundfile as sf

    a, b, _ = _cli_pair(track_factory, monkeypatch)
    out = tmp_path / "x.mp3"
    stitch_mod.main([a.path, b.path, "-o", str(out), "-n", "1"])
    data, sr = sf.read(out)
    assert sr == FINAL_SR and data.ndim == 2 and len(data) > FINAL_SR


def test_cli_rejects_unknown_format_before_analysis(track_factory, monkeypatch, tmp_path):
    a, b, calls = _cli_pair(track_factory, monkeypatch)
    with pytest.raises(SystemExit):
        stitch_mod.main([a.path, b.path, "-o", str(tmp_path / "x.xyz"), "-n", "1"])
    assert calls == []


def test_cli_rejects_unwritable_dir_before_analysis(track_factory, monkeypatch, tmp_path):
    a, b, calls = _cli_pair(track_factory, monkeypatch)
    blocker = tmp_path / "a_file"
    blocker.write_text("not a directory")
    with pytest.raises(SystemExit):
        stitch_mod.main([a.path, b.path, "-o", str(blocker / "out.wav"), "-n", "1"])
    assert calls == []


def test_cli_default_output_ignores_cwd(track_factory, monkeypatch, tmp_path):
    a, b, _ = _cli_pair(track_factory, monkeypatch)
    out_dir = tmp_path / "project_cache" / "stitch"
    monkeypatch.setattr(stitch_mod, "DEFAULT_OUT_DIR", out_dir)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    stitch_mod.main([a.path, b.path, "-n", "1"])
    assert (out_dir / "a__b.wav").is_file()
    assert not (elsewhere / "cache").exists()


def test_limiter_works_in_float32_memory():
    """No float64 full-length transients: peak extra memory stays a few times the input
    (it was ~10x, i.e. ~1 GB for a full-length stereo stitch)."""
    import tracemalloc

    rng = np.random.default_rng(0)
    y = (0.5 * rng.standard_normal((20 * FINAL_SR, 2))).astype(np.float32)
    y[::5000] = 1.5  # overs all along: the limiter is active everywhere
    stitch_mod.limit_peaks(y[:FINAL_SR], FINAL_SR)  # warm up imports
    tracemalloc.start()
    try:
        out, _ = stitch_mod.limit_peaks(y, FINAL_SR)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert out.dtype == np.float32
    assert float(np.max(np.abs(out))) <= stitch_mod.LIMIT_CEILING
    assert peak < 5 * y.nbytes, peak / y.nbytes


def test_stitch_tracks_preview_span_skips_full_render(track_factory, monkeypatch):
    a, b = _pair(track_factory)
    by_path = {a.path: a, b.path: b}
    monkeypatch.setattr(stitch_mod, "analyze_track", lambda path, **kw: by_path[path])
    spans = []
    orig = stitch_mod.render_stitch
    monkeypatch.setattr(stitch_mod, "render_stitch",
                        lambda *args, **kw: (spans.append(kw.get("span")), orig(*args, **kw))[1])
    res = stitch_mod.stitch_tracks(a.path, b.path, n_samples=2, seed=0, span="preview")
    assert spans == ["preview"]
    assert res.markers["span"] == "preview"


def test_gain_match_span_is_the_renders_source_span(track_factory, monkeypatch):
    """A's level is matched over the A samples the window actually used: here the render
    falls back (actual local stretch 1.09 > MAX_STRETCH although the global ratio 1.07 is
    beat-matchable), so A's span is the window itself, not window_n * ctx.ratio."""
    a = track_factory(name="a", bpm=110.0, n_bars=40)
    a.bpm = 112.15
    b = track_factory(name="b", freqs=B_FREQS)
    spans = []
    orig = stitch_mod.load_lanes
    monkeypatch.setattr(stitch_mod, "load_lanes",
                        lambda t, sr, mono, s0=None, s1=None:
                        (spans.append((t is a, s0, s1)), orig(t, sr, mono, s0, s1))[1])
    recipe = make_recipe(length_bars=8)
    _audio, m = render_stitch(recipe, a, b)
    res = _final_window(recipe, a, b)
    assert not res.beatmatched and not m["beatmatched"]
    assert m["stretch"] == 1.0
    (s0, s1), = [(s0, s1) for is_a, s0, s1 in spans if is_a]
    assert round((s1 - s0) * FINAL_SR) == res.window_n == res.a_src_n


def test_markers_carry_grid_offsets(track_factory):
    a, b = _pair(track_factory, a_bpm=125.0)
    _audio, m = render_stitch(make_recipe(length_bars=4), a, b)
    assert m["beatmatched"]
    assert 0.0 <= m["grid_offset_ms"] <= m["grid_offset_p90_ms"] <= 5.0


def test_proposed_recipes_replace_the_random_search(track_factory, monkeypatch):
    a, b = _pair(track_factory)
    by_path = {a.path: a, b.path: b}
    monkeypatch.setattr(stitch_mod, "analyze_track", lambda path, **kw: by_path[path])
    mine = make_recipe(length_bars=4)
    seen = []

    def propose(ctx):
        seen.append(ctx)
        return [mine]

    res = stitch_mod.stitch_tracks(a.path, b.path, propose=propose, span="preview")
    assert res.recipe == mine and np.isfinite(res.metrics["final_reward"])
    assert seen[0].a_lanes is None  # whole tracks are not read for one recipe


@pytest.mark.parametrize("gap_db", [-6.0, 6.0])
def test_louder_track_is_turned_down(track_factory, gap_db):
    """Away from the joins the matched mix is the plain one times each side's gain."""
    a, b = _pair(track_factory)
    b.bar_loudness_db = a.bar_loudness_db + gap_db
    down = 10 ** (-6.0 / 20)
    gains = stitch_mod.loudness_gains(a, b)
    assert gains == pytest.approx((1.0, down) if gap_db > 0 else (down, 1.0), rel=1e-3)
    recipe = make_recipe(length_bars=4)
    plain, m = render_stitch(recipe, a, b)
    matched, m2 = render_stitch(recipe, a, b, match_loudness=True)
    assert len(plain) == len(matched)
    head, tail = int(m["out_start_s"] * FINAL_SR), int(m["out_landing_s"] * FINAL_SR) + FINAL_SR
    np.testing.assert_allclose(matched[:head], plain[:head] * gains[0], atol=1e-3)
    np.testing.assert_allclose(matched[tail:], plain[tail:] * gains[1], atol=1e-3)
    assert (m2["gain_a"], m2["gain_b"]) == pytest.approx(
        (m["gain_a"] * gains[0], m["gain_b"] * gains[1]))
