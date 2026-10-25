from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from highlights_detector.rl_dj.beatgrid import BeatGrid
from highlights_detector.rl_dj.recipe import MAX_ENTRIES, MAX_EXITS
from highlights_detector.rl_dj.track_analysis import (
    TrackAnalysis,
    analyze_track,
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
    path, sep = _make_track(tmp_path, jump_bar=16)
    t = _analyze(tmp_path, path, sep)
    assert len(t.downbeats) == N_BARS
    assert len(t.bar_loudness_db) == N_BARS
    assert any(e.bar == 16 and "drop" in e.source for e in t.entries)
    e16 = next(e for e in t.entries if e.bar == 16)
    assert e16.time == pytest.approx(32.0)
    assert t.main_highlight_bar == 16
    assert len(t.entries) <= MAX_ENTRIES


def test_instrumental_track_has_entries(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=None)
    t = _analyze(tmp_path, path, sep, vocals=[])
    assert len(t.entries) >= 1
    assert all(e.bar >= 4 for e in t.entries)
    assert t.entries[0].source == "fallback"


def test_vocal_and_drop_merge(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=16)
    vocals = [(32.3, 3.0), (34.1, 2.0), (48.1, 6.0), (12.0, 1.0)]  # bars 16, 17, 24, 6
    t = _analyze(tmp_path, path, sep, vocals=vocals)
    top = t.entries[0]
    assert top.bar == 16
    assert top.source == "vocal+drop"
    assert top.score == pytest.approx(1.25)
    assert all(top.score > e.score for e in t.entries[1:])
    assert {e.bar for e in t.entries} == {16, 24, 6}
    assert all(e.source == "vocal" for e in t.entries[1:])
    assert not any(e.bar == 17 for e in t.entries)  # absorbed by the drop at 16


def test_entries_need_lead_in(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=2)
    t = _analyze(tmp_path, path, sep, vocals=[(2.0, 1.0), (4.1, 0.5)])
    assert len(t.entries) >= 1
    assert all(e.bar >= 4 for e in t.entries)


def test_exits_on_phrases_and_capped(tmp_path):
    path, sep = _make_track(tmp_path, jump_bar=16)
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


def test_short_track_gets_fallback_exit(tmp_path):
    # 14 bars, drop at bar 5 -> phrases 5, 13; none in [8, 10] -> fallback exit
    path, sep = _make_track(tmp_path, jump_bar=5, n_bars=14)
    t = _analyze(tmp_path, path, sep)
    assert t.main_highlight_bar == 5
    assert len(t.exits) == 1
    ex = t.exits[0]
    assert ex.source == "fallback"
    assert ex.score == 0.0
    assert ex.bar == max(4, 14 - 8)
    assert ex.time == pytest.approx(t.downbeats[ex.bar])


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
