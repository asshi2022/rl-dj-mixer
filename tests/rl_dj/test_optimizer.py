import pytest

pytest.skip("replaced in Task 9", allow_module_level=True)

import numpy as np
from highlights_detector.rl_dj.optimizer import random_search, Best


def test_random_search_returns_best_of_n(synth_lanes, sr):
    a, b = synth_lanes
    best = random_search(
        a, b, bpm_a=120.0, bpm_b=124.0, sr=sr,
        entry_scores=[0.9, 0.5, 0.3], exit_scores=[0.8, 0.4],
        n_samples=8, seed=0,
    )
    assert isinstance(best, Best)
    assert best.reward == best.metrics["final_reward"]
    assert 0 <= best.recipe.entry_choice < 3
    assert 0 <= best.recipe.exit_choice < 2


def test_random_search_best_ge_first_sample(synth_lanes, sr):
    a, b = synth_lanes
    first = random_search(a, b, 120.0, 124.0, sr, [0.9], [0.9], n_samples=1, seed=1)
    many = random_search(a, b, 120.0, 124.0, sr, [0.9], [0.9], n_samples=10, seed=1)
    assert many.reward >= first.reward


def test_random_search_saves_experiments(synth_lanes, sr, tmp_path):
    a, b = synth_lanes
    random_search(a, b, 120.0, 124.0, sr, [0.9], [0.9], n_samples=3, seed=2, save_root=tmp_path)
    assert len(list(tmp_path.iterdir())) == 3


def test_best_carries_render_result(synth_lanes, sr):
    from highlights_detector.rl_dj.render import RenderResult
    a, b = synth_lanes
    best = random_search(a, b, 120.0, 124.0, sr, [0.9], [0.9], n_samples=5, seed=0)
    assert isinstance(best.result, RenderResult)
    assert np.allclose(best.result.mix, best.mix)


def test_best_top_sorted_and_bounded(synth_lanes, sr):
    a, b = synth_lanes
    best = random_search(a, b, 120.0, 124.0, sr, [0.9, 0.5], [0.8], n_samples=8, seed=1, top_n=3)
    rewards = [t[0] for t in best.top]
    assert rewards == sorted(rewards, reverse=True)
    assert len(best.top) <= 3
    assert best.top[0][0] == best.reward
