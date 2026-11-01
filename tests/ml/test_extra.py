from itertools import combinations

import numpy as np
import pytest

from highlights_detector.ml.extra_tests import best_of, paired


def test_best_of_is_the_mean_over_all_subsets():
    r = np.random.default_rng(0).normal(size=(3, 6))
    got = best_of(r, ks=(1, 3, 6))
    for k in got:
        assert got[k] == pytest.approx(np.mean([max(c) for row in r for c in combinations(row, k)]))


def test_paired_interval_surrounds_the_difference_and_ignores_unknown():
    rng = np.random.default_rng(1)
    y = rng.normal(size=200)
    x = y + 0.5 + rng.normal(scale=0.1, size=200)
    x[0] = np.nan
    out = paired(x, y, np.repeat(np.arange(20), 10))
    assert out["interval_95"][0] < out["difference"] < out["interval_95"][1]
    assert out["difference"] == pytest.approx(0.5, abs=0.05) and out["share_better"] == 1.0
