import numpy as np
from highlights_detector.rl_dj.recipe import Recipe, LANES
from highlights_detector.rl_dj.render import RenderResult
from highlights_detector.rl_dj.reward import evaluate, _energy_score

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


def _ramp_signal(rise_at, sr=SR):
    n = sr * 4
    base = (0.2 * np.sin(2 * np.pi * 220 * np.arange(n) / sr)).astype(np.float32)
    env = np.ones(n, dtype=np.float32)
    start = int(rise_at * n)
    end = min(n, start + int(0.5 * sr))
    env[start:end] = np.linspace(1.0, 3.0, end - start)
    env[end:] = 3.0
    return (base * env).astype(np.float32)


def test_energy_build_in_landing_not_penalized_more_than_midwindow():
    # A rising energy build in the final 25% (a "drop") should score no worse
    # than the same build placed mid-window, which the asymmetric term penalizes.
    tail = _energy_score(_ramp_signal(0.8), SR)
    mid = _energy_score(_ramp_signal(0.4), SR)
    assert tail >= mid


def test_loudness_score_falls_back_without_pyloudnorm(monkeypatch):
    import sys
    from highlights_detector.rl_dj.reward import _loudness_score
    monkeypatch.setitem(sys.modules, "pyloudnorm", None)  # forces ImportError in the try-branch
    sig = (0.2 * np.sin(2 * np.pi * 220 * np.arange(SR * 2) / SR)).astype(np.float32)
    score = _loudness_score(sig, SR)
    assert isinstance(score, float)
    assert 0.0 < score <= 1.0
