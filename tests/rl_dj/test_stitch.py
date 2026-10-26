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


def test_global_peak(track_factory):
    a = track_factory(name="a", amp=0.6)  # 4 lanes x 0.6 -> raw peak ~2.4
    b = track_factory(name="b", freqs=B_FREQS, amp=0.6)
    audio, _ = render_stitch(make_recipe(length_bars=4), a, b)
    peak = float(np.max(np.abs(audio)))
    assert peak <= 0.98
    assert peak == pytest.approx(0.98, abs=1e-3)  # one scale over the whole output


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
