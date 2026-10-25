import numpy as np

from highlights_detector.rl_dj.recipe import (
    Recipe, LaneSetting, LANES, LENGTH_CHOICES, KEY_SHIFTS, EQ_LEVELS_DB, FADE_STEPS,
)


def test_random_values_on_grid():
    rng = np.random.default_rng(0)
    for _ in range(200):
        r = Recipe.random(rng, n_exit=5, n_entry=3)
        assert 0 <= r.exit_choice < 5
        assert 0 <= r.entry_choice < 3
        assert r.length_bars in LENGTH_CHOICES
        assert r.key_shift in KEY_SHIFTS
        assert set(r.a_lanes) == set(LANES) and set(r.b_lanes) == set(LANES)
        for s in list(r.a_lanes.values()) + list(r.b_lanes.values()):
            assert isinstance(s, LaneSetting)
            for e in (s.eq_low, s.eq_mid, s.eq_high):
                assert e in EQ_LEVELS_DB
            assert (s.fade_start * FADE_STEPS) == int(s.fade_start * FADE_STEPS)
            assert (s.fade_end * FADE_STEPS) == int(s.fade_end * FADE_STEPS)
            assert 0.0 <= s.fade_start < s.fade_end <= 1.0


def test_no_shift_when_disallowed():
    rng = np.random.default_rng(1)
    for _ in range(100):
        assert Recipe.random(rng, 4, 2, allow_shift=False).key_shift == 0


def test_roundtrip():
    rng = np.random.default_rng(2)
    r = Recipe.random(rng, 5, 3)
    assert Recipe.from_dict(r.to_dict()) == r


def test_no_legacy_fields():
    r = Recipe.random(np.random.default_rng(3), 2, 2)
    assert not hasattr(r, "tempo_plan")
    assert not hasattr(r, "phase_offset")
