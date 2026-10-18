import numpy as np
from highlights_detector.rl_dj.recipe import Recipe, LaneSetting, LANES, LENGTH_CHOICES, TEMPO_PLANS


def test_random_recipe_is_valid_and_in_bounds():
    rng = np.random.default_rng(0)
    r = Recipe.random(rng, n_exit=5, n_entry=7)
    assert 0 <= r.exit_choice < 5
    assert 0 <= r.entry_choice < 7
    assert r.length_bars in LENGTH_CHOICES
    assert r.tempo_plan in TEMPO_PLANS
    assert 0.0 <= r.phase_offset <= 1.0
    assert set(r.a_lanes) == set(LANES) and set(r.b_lanes) == set(LANES)
    for s in list(r.a_lanes.values()) + list(r.b_lanes.values()):
        assert isinstance(s, LaneSetting)


def test_recipe_json_round_trip():
    rng = np.random.default_rng(1)
    r = Recipe.random(rng, 5, 5)
    assert Recipe.from_dict(r.to_dict()) == r
