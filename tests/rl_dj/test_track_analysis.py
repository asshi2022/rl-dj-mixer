from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from highlights_detector.rl_dj.beatgrid import BeatGrid
from highlights_detector.rl_dj.recipe import MAX_ENTRIES, MAX_EXITS
from highlights_detector.rl_dj.track_analysis import (
    TrackAnalysis,
    analyze_track,
    _entries,
    _exits,
    entry_limit_s,
    exit_limit_s,
    load_lanes,
    load_mix,
)

SR = 22050
BAR_S = 2.0  # 120 BPM, 4/4
N_BARS = 32
DUR = N_BARS * BAR_S


def _tone(freq, n, amp):
    t = np.arange(n) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _gate(n, from_bar):
    g = np.zeros(n, dtype=np.float32)
    g[int(from_bar * BAR_S * SR):] = 1.0
    return g


class FakeSeparator:
    def __init__(self, stem_dir):
        self.dir = Path(stem_dir)
        self.calls = 0

    def stem_dir(self, song_file):
        self.calls += 1
        return self.dir


def _grid_fn(path, **kwargs):
    dur = sf.info(path).duration
    beats = np.arange(0.0, dur - 1e-6, BAR_S / 4)
    return BeatGrid(beats, np.arange(0.0, dur - 1e-6, BAR_S), 120.0, "fake")


def _raising_grid_fn(path, **kwargs):
    raise AssertionError("grid_fn must not be called on a cache hit")


def _make_track(tmp_path, jump_bar=None, name="song", n_bars=N_BARS):
    """Write a mix + 4 stereo stems. Drums/bass enter at ``jump_bar``."""
    n = int(n_bars * BAR_S * SR)
    gate = _gate(n, jump_bar) if jump_bar is not None else np.ones(n, np.float32)
    rng = np.random.default_rng(0)
    lanes = {
        "vocals": np.zeros(n, np.float32),
        "drums": (0.3 * rng.standard_normal(n)).astype(np.float32) * gate,
        "bass": _tone(60, n, 0.3) * gate,
        "other": _tone(440, n, 0.1),
    }
    if jump_bar is None:  # flat instrumental: everything constant
        lanes["drums"] = (0.3 * rng.standard_normal(n)).astype(np.float32)
    stem_dir = tmp_path / "stems" / name
    stem_dir.mkdir(parents=True)
    for lane, y in lanes.items():
        sf.write(stem_dir / f"{lane}.wav", np.stack([y, y], axis=1), SR)
    mix = sum(lanes.values())
    mix_path = tmp_path / f"{name}.wav"
    sf.write(mix_path, np.stack([mix, mix], axis=1), SR)
    return str(mix_path), FakeSeparator(stem_dir)


def _analyze(tmp_path, path, sep, vocals=(), grid_fn=_grid_fn):
    return analyze_track(
        path,
        separator=sep,
        grid_fn=grid_fn,
        vocal_fn=lambda p, d: list(vocals),
        cache_dir=str(tmp_path / "cache"),
    )


def test_drop_detected_at_energy_jump(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=10)
    t = _analyze(tmp_path, path, sep)
    assert len(t.downbeats) == N_BARS
    assert len(t.bar_loudness_db) == N_BARS
    assert any(e.bar == 10 and "drop" in e.source for e in t.entries)
    e10 = next(e for e in t.entries if e.bar == 10)
    assert e10.time == pytest.approx(20.0)
    assert t.main_highlight_bar == 10
    assert len(t.entries) <= MAX_ENTRIES


def test_instrumental_track_has_entries(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=None)
    t = _analyze(tmp_path, path, sep, vocals=[])
    assert len(t.entries) >= 1
    assert all(e.bar >= 4 for e in t.entries)
    assert t.entries[0].source == "fallback"


def test_vocal_and_drop_merge(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=10)
    vocals = [(20.3, 3.0), (22.1, 2.0), (24.1, 6.0), (12.0, 1.0)]  # bars 10, 11, 12, 6
    t = _analyze(tmp_path, path, sep, vocals=vocals)
    top = t.entries[0]
    assert top.bar == 10
    assert top.source == "vocal+drop"
    assert top.score == pytest.approx(1.25)
    assert all(top.score > e.score for e in t.entries[1:])
    assert {e.bar for e in t.entries} == {10, 12, 6}
    assert all(e.source == "vocal" for e in t.entries[1:])
    assert not any(e.bar == 11 for e in t.entries)  # absorbed by the drop at 10


def test_entries_need_lead_in(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=2)
    t = _analyze(tmp_path, path, sep, vocals=[(2.0, 1.0), (4.1, 0.5)])
    assert len(t.entries) >= 1
    assert all(e.bar >= 4 for e in t.entries)


def test_exits_on_phrases_and_capped(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=10)
    t = _analyze(tmp_path, path, sep, vocals=[(20.0, 1.0)])
    n_bars = len(t.downbeats)
    assert len(t.exits) >= 1
    assert len(t.exits) <= MAX_EXITS
    times = [e.time for e in t.exits]
    assert times == sorted(times)
    for e in t.exits:
        assert e.bar % 8 == t.main_highlight_bar % 8
        assert 8 <= e.bar <= n_bars - 4
        assert e.time == pytest.approx(t.downbeats[e.bar])
    assert all(b % 8 == t.main_highlight_bar % 8 for b in t.phrase_bars)
    assert t.phrase_bars.dtype.kind == "i"


def test_cache_roundtrip(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=16)
    first = _analyze(tmp_path, path, sep, vocals=[(48.1, 2.0)])
    assert list((tmp_path / "cache").glob("*.json"))
    second = _analyze(tmp_path, path, sep, vocals=[], grid_fn=_raising_grid_fn)
    assert sep.calls == 1
    assert second == first
    assert second.to_json() == first.to_json()
    assert isinstance(second.downbeats, np.ndarray)
    assert second.phrase_bars.dtype.kind == "i"
    assert second.bar_vocal.dtype.kind == "f"
    assert second.grid_backend == "fake"


def test_grid_backend_unknown_when_missing(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=16)

    class NoBackend:
        def __init__(self, g):
            self.beats, self.downbeats, self.bpm = g.beats, g.downbeats, g.bpm

    t = _analyze(tmp_path, path, sep, grid_fn=lambda p, **kw: NoBackend(_grid_fn(p)))
    assert t.grid_backend == "unknown"
    assert TrackAnalysis.from_json(t.to_json()).grid_backend == "unknown"


def test_exit_fallback_when_no_phrase_in_zone(tmp_path):
    # 14 bars (28 s), drop at bar 5 -> phrases 5, 13; zone >= 16.8 s is bars 9..10 -> no phrase there,
    # so every downbeat bar in the zone with a tail is an exit candidate
    path, sep = _make_track(tmp_path, jump_bar=5, n_bars=14)
    t = _analyze(tmp_path, path, sep)
    assert t.main_highlight_bar == 5
    assert {e.bar for e in t.exits} == {9, 10}
    for e in t.exits:
        assert e.source == "zone"
        assert e.time >= exit_limit_s(t.duration)
        assert e.time == pytest.approx(t.downbeats[e.bar])


def test_too_short_track_raises(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=None, n_bars=7)
    with pytest.raises(ValueError, match="too short"):
        _analyze(tmp_path, path, sep)


def test_json_roundtrip_without_cache(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=16)
    t = _analyze(tmp_path, path, sep)
    again = TrackAnalysis.from_json(t.to_json())
    assert again == t
    np.testing.assert_array_equal(again.beats, t.beats)


def test_profiles_normalised(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=16)
    t = _analyze(tmp_path, path, sep)
    for prof in (t.bar_bass, t.bar_drums):
        assert prof.max() == pytest.approx(1.0)
        assert prof.min() >= 0.0
        assert prof[:16].max() < 0.05
    assert np.all(t.bar_vocal == 0.0)
    assert t.bar_loudness_db[20] > t.bar_loudness_db[10] + 3


def test_load_lanes_and_mix_read_span(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=16)
    t = _analyze(tmp_path, path, sep)
    lanes = load_lanes(t, sr=44100, mono=False, start_s=30.0, end_s=34.0)
    assert set(lanes) == {"vocals", "drums", "bass", "other"}
    for y in lanes.values():
        assert y.shape == (4 * 44100, 2)
    # bass enters at 32 s: silent first half, loud second half
    bass = lanes["bass"]
    assert np.abs(bass[: 44100]).max() < 1e-3
    assert np.abs(bass[-44100:]).max() > 0.2
    mono = load_lanes(t, sr=SR, mono=True, start_s=0.0, end_s=1.0)
    assert mono["other"].shape == (SR,)
    mix = load_mix(t, sr=SR, mono=False, start_s=10.0, end_s=12.0)
    assert mix.shape == (2 * SR, 2)
    mix_mono = load_mix(t, sr=SR, mono=True, start_s=10.0, end_s=12.0)
    assert mix_mono.shape == (2 * SR,)


@pytest.mark.parametrize("sr,mono", [(44100, False), (SR, True)])
def test_lanes_and_mix_same_length_on_fractional_span(tmp_path, sr, mono):
    path, sep = _make_track(tmp_path, jump_bar=16)
    t = _analyze(tmp_path, path, sep)
    start, end = 1.00001, 2.00002
    n = round(end * sr) - round(start * sr)
    lanes = load_lanes(t, sr=sr, mono=mono, start_s=start, end_s=end)
    mix = load_mix(t, sr=sr, mono=mono, start_s=start, end_s=end)
    shape = (n,) if mono else (n, 2)
    assert mix.shape == shape
    for y in lanes.values():
        assert y.shape == shape


@pytest.mark.parametrize("mono", [False, True])
def test_empty_span_returns_empty_arrays(tmp_path, mono):
    path, sep = _make_track(tmp_path, jump_bar=16)
    t = _analyze(tmp_path, path, sep)
    shape = (0,) if mono else (0, 2)
    for start, end in ((5.0, 5.0), (6.0, 5.0)):
        assert load_mix(t, sr=44100, mono=mono, start_s=start, end_s=end).shape == shape
        for y in load_lanes(t, sr=44100, mono=mono, start_s=start, end_s=end).values():
            assert y.shape == shape


def test_zone_limits():
    assert entry_limit_s(200.0) == pytest.approx(40.0)
    assert entry_limit_s(100.0) == pytest.approx(40.0)
    assert exit_limit_s(200.0) == pytest.approx(160.0)
    assert exit_limit_s(100.0) == pytest.approx(60.0)
    assert entry_limit_s(120.0) == pytest.approx(24.0)
    assert exit_limit_s(120.0) == pytest.approx(96.0)


def test_entries_within_20_percent(tmp_path):
    # 200 s track, vocal cues at 15 % (30 s) and 60 % (120 s)
    path, sep = _make_track(tmp_path, jump_bar=None, n_bars=100)
    t = _analyze(tmp_path, path, sep, vocals=[(30.0, 1.0), (120.0, 1.0)])
    assert [e.bar for e in t.entries] == [15]
    assert all(e.time <= 0.2 * t.duration + 1e-6 for e in t.entries)


def test_short_track_entry_zone_40_percent(tmp_path):
    # 100 s track, cue at 35 % -> kept; cue at 60 % -> dropped
    path, sep = _make_track(tmp_path, jump_bar=None, n_bars=50)
    t = _analyze(tmp_path, path, sep, vocals=[(35.0, 1.0), (60.0, 1.0)])
    assert [e.bar for e in t.entries] == [17]
    assert t.entries[0].time <= 0.4 * t.duration


def test_entry_fallback_inside_zone(tmp_path):
    # only drop at 70 % of a 200 s track
    path, sep = _make_track(tmp_path, jump_bar=70, n_bars=100)
    t = _analyze(tmp_path, path, sep)
    assert [e.source for e in t.entries] == ["fallback"]
    assert t.entries[0].time <= 0.2 * t.duration + 1e-6
    assert t.entries[0].bar >= 4


def test_exits_after_80_percent(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=10, n_bars=100)
    t = _analyze(tmp_path, path, sep)
    assert t.exits
    assert all(e.time >= 0.8 * t.duration - 1e-6 for e in t.exits)
    assert all(e.bar <= t.n_bars - 4 for e in t.exits)


def test_short_track_exit_zone_60_percent(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=10, n_bars=50)
    t = _analyze(tmp_path, path, sep)
    assert t.exits
    assert all(e.time >= 0.6 * t.duration - 1e-6 for e in t.exits)


def test_entry_fallback_picks_best_in_zone_bar():
    downbeats = np.arange(100) * 2.0  # 200 s -> zone is bars 4..20
    raw = np.zeros(100)
    raw[60] = 5.0  # big drop outside the zone
    raw[9] = 0.05  # small in-zone jump (below DROP_MIN, not a candidate)
    raw[12] = 0.03
    loud = np.zeros(100)
    cues = _entries({}, {}, loud, downbeats, 200.0, raw)
    assert [(c.bar, c.source, c.score) for c in cues] == [(9, "fallback", 0.0)]


def test_entry_fallback_tie_breaks_on_loudness():
    downbeats = np.arange(100) * 2.0
    loud = np.zeros(100)
    loud[15] = 3.0  # loudest in zone; louder bar at 70 is outside
    loud[70] = 9.0
    cues = _entries({}, {}, loud, downbeats, 200.0, np.zeros(100))
    assert cues[0].bar == 15 and cues[0].source == "fallback"


def test_entry_fallback_empty_zone_uses_lead_in():
    downbeats = np.arange(100) * 40.0  # first bars far past the limit
    cues = _entries({}, {}, np.zeros(100), downbeats, 200.0, np.zeros(100))
    assert cues[0].bar == 4 and cues[0].source == "fallback"


def test_exit_last_resort_fallback():
    # 9 bars of 2 s = 18 s (short: zone >= 10.8 s = bar 6 > n-4); bars after the zone need 4 tail bars -> none fit
    downbeats = np.arange(9) * 2.0
    cues = _exits(np.array([5]), downbeats, 18.0, np.zeros(9))
    assert [(c.bar, c.source, c.score) for c in cues] == [(4, "fallback", 0.0)]


def test_downbeats_regularised_to_majority_phase(tmp_path):
    """beat_this-style downbeats on phase 1 with one spurious extra and one missing:
    the analysis keeps every 4th beat on the majority phase."""
    path, sep = _make_track(tmp_path, jump_bar=10)

    def glitchy_grid(p, **kw):
        g = _grid_fn(p)
        down = list(g.beats[1::4])
        del down[5]  # a missed downbeat
        down.append(g.beats[22])  # a spurious one on phase 2
        return BeatGrid(g.beats, np.sort(np.asarray(down)), g.bpm, "fake")

    t = _analyze(tmp_path, path, sep, grid_fn=glitchy_grid)
    np.testing.assert_array_equal(t.downbeats, t.beats[1::4])
    assert len(t.bar_loudness_db) == len(t.downbeats)


def test_downbeats_kept_when_too_few_beats():
    from highlights_detector.rl_dj.track_analysis import regularise_downbeats

    beats = np.arange(7) * 0.5
    down = np.array([0.5, 2.5])
    np.testing.assert_array_equal(regularise_downbeats(beats, down), down)
    # no tracker downbeats at all: phase 0
    beats = np.arange(16) * 0.5
    np.testing.assert_array_equal(regularise_downbeats(beats, np.array([])), beats[0::4])


def test_cache_hit_reseparates_missing_stem(tmp_path):
    """A cached analysis whose stems were deleted re-runs the separator (keeps the analysis)."""
    path, sep = _make_track(tmp_path, jump_bar=16)
    first = _analyze(tmp_path, path, sep)
    drums = Path(first.stem_dir) / "drums.wav"
    saved = drums.read_bytes()
    drums.unlink()

    class Restoring(FakeSeparator):
        def stem_dir(self, song_file):
            drums.write_bytes(saved)  # what Demucs would do
            return super().stem_dir(song_file)

    sep2 = Restoring(first.stem_dir)
    second = _analyze(tmp_path, path, sep2, grid_fn=_raising_grid_fn)
    assert sep2.calls == 1
    assert drums.exists()
    assert second == first


def test_cache_hit_with_stems_skips_separator(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=16)
    _analyze(tmp_path, path, sep)
    sep2 = FakeSeparator(sep.dir)
    _analyze(tmp_path, path, sep2, grid_fn=_raising_grid_fn)
    assert sep2.calls == 0


def test_default_cache_dirs_are_under_the_project_root():
    import inspect

    from highlights_detector.rl_dj import stitch, stitch_ui, track_analysis

    root = Path(__file__).resolve().parents[2]
    default = inspect.signature(analyze_track).parameters["cache_dir"].default
    assert Path(default) == root / "cache" / "analysis"
    assert stitch_ui.UI_CACHE == root / "cache" / "ui"
    assert stitch.DEFAULT_OUT_DIR == root / "cache" / "stitch"
    assert track_analysis.PROJECT_ROOT == root


def test_exit_prescore_formula():
    downbeats = np.arange(20) * 2.0  # 40 s (short): zone starts at 24 s
    bar_vocal = np.zeros(20)
    bar_vocal[15], bar_vocal[16] = 0.2, 0.6
    cues = _exits(np.array([16]), downbeats, 40.0, bar_vocal)
    assert [(c.bar, c.source) for c in cues] == [(16, "phrase")]
    assert cues[0].score == pytest.approx(0.55 * 32.0 / 40.0 + 0.45 * (1.0 - 0.2))


def test_zone_fallback_exits_are_labelled_zone():
    downbeats = np.arange(20) * 2.0
    cues = _exits(np.array([3]), downbeats, 40.0, np.zeros(20))  # no phrase bar in the zone
    assert cues and {c.source for c in cues} == {"zone"}
    assert {c.bar for c in cues} == set(range(12, 17))


# --------------------------------------------------------------------------- per-segment phase
# One phase for the whole track put anchors 1-3 beats off the bar line on tracks whose
# beat_this downbeats change phase (missed/extra beat, section change).


def test_downbeat_phase_follows_tracker_after_missed_beat():
    """The beat list misses beat 43 (an off-beat): bar lines after it sit one list index
    earlier, so the global majority phase put every later downbeat one beat late."""
    from highlights_detector.rl_dj.track_analysis import regularise_downbeats

    true = np.arange(80) * 0.5
    raw = true[1::4]  # beat_this downbeats, true bar lines
    beats = np.delete(true, 43)
    np.testing.assert_array_equal(regularise_downbeats(beats, raw), raw)


def test_downbeat_phase_switches_only_after_three_agreeing_downbeats():
    """No beat gap: the tracker's bar line moves by 2 beats at beat 42 (section change).
    One stray downbeat (beat 21) and two consecutive ones on another phase (23, 27) do not
    switch the phase; the run from beat 42 does."""
    from highlights_detector.rl_dj.track_analysis import regularise_downbeats

    beats = np.arange(100) * 0.5
    idx = [0, 4, 8, 12, 16, 21, 23, 27, 32, 36, 40] + list(range(42, 100, 4))
    expected = list(range(0, 41, 4)) + list(range(42, 100, 4))
    np.testing.assert_array_equal(regularise_downbeats(beats, beats[idx]), beats[expected])


def test_downbeat_phase_after_extra_beat_absorbs_the_short_bar():
    """An extra (spurious) beat in the list shifts later bar lines one index late; the bar
    before the switch absorbs it (5 beats) instead of leaving a 1-beat bar."""
    from highlights_detector.rl_dj.track_analysis import regularise_downbeats

    true = np.arange(80) * 0.5
    raw = true[2::4]
    beats = np.sort(np.append(true, 20.25))  # extra beat between beats 40 and 41
    np.testing.assert_array_equal(regularise_downbeats(beats, raw), raw)


def test_downbeat_phase_of_an_ambiguous_intro_comes_from_its_own_downbeats():
    """039658-like: the tracker marks every 2nd beat in the intro (phases 1 and 3
    alternate, no 3 agree in a row), then settles on phase 0 at beat 36. The intro takes
    the majority of its first downbeats (1), not the phase of a later section."""
    from highlights_detector.rl_dj.track_analysis import regularise_downbeats

    beats = np.arange(100) * 0.5
    idx = [0] + list(range(1, 34, 2)) + list(range(36, 100, 4))
    expected = list(range(1, 34, 4)) + list(range(36, 100, 4))
    np.testing.assert_array_equal(regularise_downbeats(beats, beats[idx]), beats[expected])


def test_downbeat_phase_left_when_no_recent_downbeat_supports_it():
    """After beat 36 the tracker wobbles between phases 2 and 3 (never 3 in a row) and
    never marks phase 0 again: four downbeats without support move the phase to the
    earliest majority of those four (2), from its first downbeat there (42). The old
    phase runs up to the switch (a 2-beat bar 40 -> 42)."""
    from highlights_detector.rl_dj.track_analysis import regularise_downbeats

    beats = np.arange(100) * 0.5
    tail = [k for start in range(42, 100, 8) for k in (start, start + 5) if k < 100]
    idx = list(range(0, 37, 4)) + tail
    expected = list(range(0, 41, 4)) + list(range(42, 100, 4))
    np.testing.assert_array_equal(regularise_downbeats(beats, beats[idx]), beats[expected])


# --------------------------------------------------------------------------- virtual beat index
# beat_this tracks some stretches at half rate (wet_shoes: 105 IBIs of 2x the median). Each
# tracked beat there spans two beats of the track's tempo: bar lines count virtual beats.


def test_half_rate_intro_keeps_bars_at_the_track_tempo():
    """24 half-rate tracked beats (1.0 s apart; tracker downbeats every 4 tracked beats),
    then normal 0.5 s beats: no bar shorter than 2 tracked beats, and every tracker
    downbeat is a regularised downbeat (the normal part equals the tracker's)."""
    from highlights_detector.rl_dj.track_analysis import regularise_downbeats

    intro = np.arange(24) * 1.0
    main = 24.0 + np.arange(80) * 0.5
    beats = np.concatenate([intro, main])
    raw = np.concatenate([intro[::4], main[::4]])
    got = regularise_downbeats(beats, raw)
    idx = np.array([int(np.argmin(np.abs(beats - t))) for t in got])
    assert np.min(np.diff(idx)) >= 2
    assert set(np.round(raw, 6)) <= set(np.round(got, 6))
    np.testing.assert_array_equal(got[got >= 24.0], main[::4])
    # the intro's bars are 2 s long (4 beats at the track tempo), not 1 tracked beat each
    assert np.allclose(np.diff(got[got < 24.0]), 2.0)


def test_half_rate_stretches_keep_bar_count_sane():
    """wet_shoes-like grid: 143 BPM, alternating 16-beat normal and half-rate stretches;
    the number of bars stays duration / bar length within 15 %."""
    from highlights_detector.rl_dj.track_analysis import regularise_downbeats

    ibi = 60.0 / 143.0
    true = np.arange(0, 600) * ibi
    keep = np.ones(len(true), bool)
    for start in range(16, 600, 32):  # every other 16-beat stretch tracked at half rate
        keep[start + 1:start + 16:2] = False
    beats = true[keep]
    raw = true[::4][np.isin(np.round(true[::4], 9), np.round(beats, 9))]
    got = regularise_downbeats(beats, raw)
    expected = (true[-1] - true[0]) / (4 * ibi)
    assert abs(len(got) / expected - 1.0) <= 0.15, (len(got), expected)


def test_large_gap_still_splits_segments():
    """A gap of more than 4x the median IBI (a break) starts an independent segment."""
    from highlights_detector.rl_dj.track_analysis import regularise_downbeats

    first = np.arange(40) * 0.5
    second = 25.3 + np.arange(40) * 0.5  # 5.8 s break, not a whole number of beats
    beats = np.concatenate([first, second])
    raw = np.concatenate([first[1::4], second[2::4]])
    np.testing.assert_array_equal(regularise_downbeats(beats, raw), raw)


def test_segment_start_waits_for_a_majority():
    """First four tracker downbeats on four different phases: the start phase is the
    first one that gets a second vote (2), not the first one seen."""
    from highlights_detector.rl_dj.track_analysis import regularise_downbeats

    beats = np.arange(100) * 0.5
    idx = [1, 4, 11, 14, 18, 22, 26, 30] + list(range(34, 100, 4))
    expected = list(range(2, 100, 4))
    np.testing.assert_array_equal(regularise_downbeats(beats, beats[idx]), beats[expected])
