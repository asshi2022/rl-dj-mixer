import numpy as np
from highlights_detector.rl_dj.recipe import Recipe, LANES
from highlights_detector.rl_dj.render import RenderResult
from highlights_detector.rl_dj.reward import evaluate

SR = 22050


def _quiet(n=SR * 4):
    return np.zeros(n, dtype=np.float32)


def _tone(freq, n=SR * 4, amp=0.3):
    return (amp * np.sin(2 * np.pi * freq * np.arange(n) / SR)).astype(np.float32)


def _result(a_lanes, b_lanes):
    mix = sum(a_lanes.values()) + sum(b_lanes.values())
    return RenderResult(mix=mix.astype(np.float32), a_lanes=a_lanes, b_lanes=b_lanes, sr=SR)


def _recipe():
    return Recipe.random(np.random.default_rng(0), 1, 1)


def test_evaluate_returns_all_component_keys():
    a = {l: _tone(200 + i * 50) for i, l in enumerate(LANES)}
    b = {l: _quiet() for l in LANES}
    m = evaluate(_result(a, b), _recipe(), entry_highlight_score=0.5)
    for key in ("beat_score", "harmonic_score", "energy_score", "spectral_score",
                "loudness_score", "vocal_overlap_penalty", "bass_overlap_penalty",
                "highlight_bonus", "final_reward"):
        assert key in m


def test_vocal_overlap_penalized():
    # Both vocals loud simultaneously -> higher penalty than one silent.
    a = {l: _quiet() for l in LANES}
    b = {l: _quiet() for l in LANES}
    a["vocals"] = _tone(330)
    b_clash = dict(b); b_clash["vocals"] = _tone(392)
    clash = evaluate(_result(a, b_clash), _recipe(), 0.5)["vocal_overlap_penalty"]
    clean = evaluate(_result(a, b), _recipe(), 0.5)["vocal_overlap_penalty"]
    assert clash > clean


def test_higher_highlight_score_raises_reward():
    a = {l: _tone(200 + i * 50) for i, l in enumerate(LANES)}
    b = {l: _quiet() for l in LANES}
    low = evaluate(_result(a, b), _recipe(), 0.1)["final_reward"]
    high = evaluate(_result(a, b), _recipe(), 0.9)["final_reward"]
    assert high > low
