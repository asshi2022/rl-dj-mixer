import numpy as np
from highlights_detector.rl_dj.transition_waveform import (
    crossover_time, bar_grid_times, TransitionWaveformBuilder, HOP,
)
from highlights_detector.rl_dj.render import RenderResult
from highlights_detector.rl_dj.recipe import Recipe, LANES

SR = 22050


def test_crossover_time_detects_rise():
    a = np.linspace(1.0, 0.0, 100).astype(np.float32)  # falling
    b = np.linspace(0.0, 1.0, 100).astype(np.float32)  # rising
    xt = crossover_time(a, b, SR, HOP)
    assert xt is not None
    assert abs(xt - 50 * HOP / SR) < 5 * HOP / SR


def test_crossover_none_when_never():
    a = np.ones(50, dtype=np.float32)
    b = np.zeros(50, dtype=np.float32)
    assert crossover_time(a, b, SR) is None


def test_bar_grid_count():
    bar_sec = 60.0 / 120.0 * 4  # 120 BPM, 4 beats/bar
    times = bar_grid_times(8 * bar_sec, 120.0)  # 8-bar window
    assert len(times) == 9  # ticks at bars 0..8 inclusive


def test_build_writes_png(tmp_path):
    n = SR * 4
    a = {l: (0.2 * np.sin(2 * np.pi * 220 * np.arange(n) / SR)).astype(np.float32) for l in LANES}
    b = {l: (0.2 * np.sin(2 * np.pi * 330 * np.arange(n) / SR)).astype(np.float32) for l in LANES}
    mix = (sum(a.values()) + sum(b.values())).astype(np.float32)
    res = RenderResult(mix=mix, a_lanes=a, b_lanes=b, sr=SR)
    rec = Recipe.random(np.random.default_rng(0), 1, 1)
    out = str(tmp_path / "wf.png")
    assert TransitionWaveformBuilder().build(res, rec, 120.0, out) == out
    assert (tmp_path / "wf.png").stat().st_size > 0
