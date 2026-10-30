import os

import numpy as np
import pytest

from highlights_detector.rl_dj.beatgrid import (
    beatmatchable,
    detect_grid,
    fold_tempo,
)

SR = 22050


def _click(freq, n, amp):
    t = np.arange(n) / SR
    return amp * np.sin(2 * np.pi * freq * t) * np.exp(-t * 60)


def _click_track():
    dur, bpm = 30, 120
    spb = 60 / bpm
    y = np.zeros(int(dur * SR))
    low = np.zeros_like(y)
    k = 0
    t = 0.5
    while t < dur - 0.3:
        i = int(round(t * SR))
        if k % 4 == 0:
            c = _click(1000, 2000, 1.0)
            y[i:i + len(c)] += c[: len(y) - i]
            kick = _click(60, 4000, 1.0)
            kick = kick[: len(y) - i]
            y[i:i + len(kick)] += kick
            low[i:i + len(kick)] += kick
        else:
            c = _click(1000, 2000, 0.4)
            y[i:i + len(c)] += c[: len(y) - i]
        k += 1
        t += spb
    return y, low


def test_librosa_grid_on_accented_click_track():
    y, low = _click_track()
    g = detect_grid(None, "librosa", y, SR, low)
    assert g.backend == "librosa"
    assert abs(g.bpm - 120) < 2
    assert abs(((g.downbeats[0] - 0.5 + 1.0) % 2.0) - 1.0) < 0.05
    assert abs(np.median(np.diff(g.downbeats)) - 2.0) < 0.05


def test_fold_tempo_half_double():
    assert fold_tempo(70, 140) == (2.0, 1.0)
    m, ratio = fold_tempo(85.7, 142.9)
    assert m == 2.0
    assert abs(ratio - 142.9 / 171.4) < 1e-3
    assert beatmatchable(0.8337) is False
    m, ratio = fold_tempo(85.7, 93.7)  # +9.3 %: beyond the 8 % cap
    assert m == 1.0
    assert beatmatchable(ratio) is False
    m, ratio = fold_tempo(85.7, 91.0)
    assert m == 1.0
    assert beatmatchable(ratio) is True


def test_max_stretch_is_8_percent():
    from highlights_detector.rl_dj.beatgrid import MAX_STRETCH
    assert MAX_STRETCH == 0.08
    assert beatmatchable(1.09) is False
    assert beatmatchable(1.07) is True


@pytest.mark.slow
def test_beat_this_smoke():
    pytest.importorskip("beat_this")
    if not os.path.exists("test.mp3"):
        pytest.skip("test.mp3 absent")
    g = detect_grid("test.mp3")
    assert 80 < g.bpm < 92
    assert len(g.downbeats) > 20
    assert g.backend == "beat_this"


def test_auto_falls_back_with_warning(monkeypatch):
    from highlights_detector.rl_dj import beatgrid

    def boom(path):
        raise RuntimeError("no model")

    monkeypatch.setattr(beatgrid, "_beat_this", boom)
    y, low = _click_track()
    with pytest.warns(UserWarning, match="beat_this failed"):
        g = detect_grid(None, "auto", y, SR, low)
    assert g.backend == "librosa"


def test_silence_raises_too_few_beats():
    with pytest.raises(ValueError, match="too few beats"):
        detect_grid(None, "librosa", np.zeros(2 * SR), SR, None)


# --------------------------------------------------------------------------- precise tempo
# beat_this reports beats on a 50 fps frame grid: median(IBI) snaps the tempo to a multiple
# of 20 ms (~1.4 % off), which drifts a beat-matched A 100-350 ms off B's beats.


def _quantised(bpm, n, t0=0.313, frame=0.02):
    return np.round((t0 + np.arange(n) * 60.0 / bpm) / frame) * frame


def test_bpm_from_quantised_beats_is_precise():
    from highlights_detector.rl_dj.beatgrid import _bpm_from_beats

    for bpm in (86.0, 87.0, 123.4, 140.7):
        beats = _quantised(bpm, 300)
        assert 60.0 / np.median(np.diff(beats)) != pytest.approx(bpm, rel=2e-3)  # the old way
        assert _bpm_from_beats(beats) == pytest.approx(bpm, rel=2e-3)


def test_precise_ibi_local_window_of_quantised_beats():
    from highlights_detector.rl_dj.beatgrid import precise_ibi

    beats = _quantised(86.0, 300)
    ibi = 60.0 / 86.0
    lo = float(beats[100])
    assert precise_ibi(beats, lo, lo + 16 * ibi) == pytest.approx(ibi, rel=3e-3)  # 4 bars
    assert precise_ibi(beats, lo, lo + 64 * ibi) == pytest.approx(ibi, rel=5e-4)  # 16 bars


def test_precise_ibi_ignores_irregular_beats():
    """A missed beat, an extra beat and a half-rate stretch only break the regular runs."""
    from highlights_detector.rl_dj.beatgrid import precise_ibi

    beats = list(np.arange(200) * 0.5)
    del beats[150]  # missed beat: one 1.0 s IBI
    beats.insert(100, 50.25)  # extra beat: two 0.25 s IBIs
    beats = np.asarray(beats)
    beats = np.concatenate([beats[:20:2], beats[20:]])  # half-rate intro
    assert precise_ibi(beats) == pytest.approx(0.5, abs=1e-9)


def test_precise_ibi_time_limits_and_minimum_count():
    from highlights_detector.rl_dj.beatgrid import precise_ibi

    beats = np.concatenate([np.arange(40) * 0.5, 20.0 + np.arange(1, 41) * 0.48])
    assert precise_ibi(beats, None, 19.5) == pytest.approx(0.5)
    assert precise_ibi(beats, 20.0, None) == pytest.approx(0.48)
    assert precise_ibi(beats, 2.0, 2.0 + 7 * 0.5) is None  # 7 regular IBIs
    assert precise_ibi(beats, 2.0, 2.0 + 8 * 0.5) == pytest.approx(0.5)  # 8
    assert precise_ibi(np.array([1.0])) is None


def test_fit_beat_refines_a_quantised_anchor():
    from highlights_detector.rl_dj.beatgrid import fit_beat

    ibi = 60.0 / 86.0
    true = 0.313 + np.arange(300) * ibi
    beats = _quantised(86.0, 300)
    beats[150] -= 0.02  # the anchor beat one frame early as well
    got = fit_beat(beats, beats[150], ibi, beats[150] - 32 * ibi, beats[150])
    assert abs(got - true[150]) < 0.003
    # a run shorter than ANCHOR_MIN_RUN: unchanged
    sparse = np.array([0.0, 0.7, 2.0, 2.7, 4.5])
    assert fit_beat(sparse, 2.0, 0.7) == 2.0
    # a refinement beyond ANCHOR_MAX_SHIFT_S is not a quantisation error: unchanged
    grid = np.arange(40) * 0.5
    grid[20] += 0.05  # 10 % of the IBI: still a regular run, but 47 ms off its line
    assert fit_beat(grid, grid[20], 0.5, grid[20] - 5.0, grid[20] + 5.0) == grid[20]
