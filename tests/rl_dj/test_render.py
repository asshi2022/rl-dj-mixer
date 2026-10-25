import pytest

pytest.skip("replaced in Task 7", allow_module_level=True)

import numpy as np
from highlights_detector.rl_dj.recipe import Recipe, BEATS_PER_BAR, LANES
from highlights_detector.rl_dj.render import render, RenderResult


def _expected_len(length_bars, target_bpm, sr):
    return int(length_bars * (60.0 / target_bpm * BEATS_PER_BAR) * sr)


def test_render_window_length_matches_tempo_plan(synth_lanes, sr):
    a, b = synth_lanes
    rng = np.random.default_rng(3)
    r = Recipe.random(rng, 1, 1)
    r = r.__class__(**{**r.__dict__, "tempo_plan": "A", "length_bars": 8})
    res = render(r, a, b, bpm_a=120.0, bpm_b=128.0, sr=sr)
    assert isinstance(res, RenderResult)
    assert len(res.mix) == _expected_len(8, 120.0, sr)
    for lane in LANES:
        assert len(res.a_lanes[lane]) == len(res.mix)
        assert len(res.b_lanes[lane]) == len(res.mix)


def test_render_is_deterministic(synth_lanes, sr):
    a, b = synth_lanes
    r = Recipe.random(np.random.default_rng(4), 1, 1)
    m1 = render(r, a, b, 120.0, 120.0, sr).mix
    m2 = render(r, a, b, 120.0, 120.0, sr).mix
    assert np.allclose(m1, m2)


def test_render_peak_bounded(synth_lanes, sr):
    a, b = synth_lanes
    r = Recipe.random(np.random.default_rng(5), 1, 1)
    res = render(r, a, b, 120.0, 120.0, sr)
    assert np.max(np.abs(res.mix)) <= 0.99


def test_render_lanes_sum_to_mix(synth_lanes, sr):
    a, b = synth_lanes
    r = Recipe.random(np.random.default_rng(7), 1, 1)
    res = render(r, a, b, 120.0, 120.0, sr)
    recon = sum(res.a_lanes.values()) + sum(res.b_lanes.values())
    assert np.allclose(recon, res.mix, atol=1e-5)
    assert np.max(np.abs(res.mix)) <= 0.99
