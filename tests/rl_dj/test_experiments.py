import json
import numpy as np
from highlights_detector.rl_dj.recipe import Recipe
from highlights_detector.rl_dj.experiments import save_experiment


def test_save_experiment_writes_files_and_increments(tmp_path):
    r = Recipe.random(np.random.default_rng(0), 3, 3)
    mix = np.zeros(2205, dtype=np.float32)
    d1 = save_experiment(tmp_path, r, {"final_reward": 1.0}, mix, 22050)
    d2 = save_experiment(tmp_path, r, {"final_reward": 2.0}, mix, 22050)
    assert d1.name == "0001" and d2.name == "0002"
    assert (d1 / "recipe.json").exists()
    assert (d1 / "metrics.json").exists()
    assert (d1 / "transition.wav").exists()
    loaded = Recipe.from_dict(json.loads((d1 / "recipe.json").read_text()))
    assert loaded == r


def test_save_experiment_writes_non_finite_metrics_as_null(tmp_path):
    import json

    r = Recipe.random(np.random.default_rng(0), 2, 2)
    d = save_experiment(tmp_path, r, {"beat_alignment": float("nan"), "x": float("inf"),
                                      "final_reward": 1.5}, np.zeros(100), 22050)
    text = (d / "metrics.json").read_text()
    assert "NaN" not in text and "Infinity" not in text
    got = json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert got == {"beat_alignment": None, "x": None, "final_reward": 1.5}
