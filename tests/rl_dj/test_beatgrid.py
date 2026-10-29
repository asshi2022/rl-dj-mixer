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
