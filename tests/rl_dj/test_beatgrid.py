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


def test_librosa_grid_on_accented_click_track():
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
    g = detect_grid(None, "librosa", y, SR, low)
    assert abs(g.bpm - 120) < 2
    assert abs(((g.downbeats[0] - 0.5 + 1.0) % 2.0) - 1.0) < 0.05
    assert abs(np.median(np.diff(g.downbeats)) - 2.0) < 0.05


def test_fold_tempo_half_double():
    assert fold_tempo(70, 140) == (2.0, 1.0)
    m, ratio = fold_tempo(85.7, 142.9)
    assert m == 2.0
    assert abs(ratio - 142.9 / 171.4) < 1e-3
    assert beatmatchable(0.8337) is False
    m, ratio = fold_tempo(85.7, 93.7)
    assert m == 1.0
    assert beatmatchable(ratio) is True


@pytest.mark.slow
def test_beat_this_smoke():
    pytest.importorskip("beat_this")
    if not os.path.exists("test.mp3"):
        pytest.skip("test.mp3 absent")
    g = detect_grid("test.mp3")
    assert 80 < g.bpm < 92
    assert len(g.downbeats) > 20
