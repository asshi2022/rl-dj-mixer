import json

import joblib
import numpy as np

from highlights_detector.ml import compat
from highlights_detector.ml.env import METRICS


def _write(root, split, n, seed):
    """Pairs whose best reward grows with the first feature; the second one is noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 4, 3)).astype(np.float32)
    m = np.zeros((n, 30, len(METRICS)), np.float32)
    m[:, :, -1] = x[:, 0, 0, None] * 2 + rng.normal(scale=0.5, size=(n, 30))
    m[0, 5:] = np.nan  # some recipes could not be rendered
    np.savez(root / f"pairs_{split}.npz", x=x, metrics=m,
             pairs=np.array([(f"a{k % 20}", f"b{k}") for k in range(n)]),
             names=np.array(["signal", "noise", "prescore"]))


def test_classifier_finds_the_signal_and_reports_honestly(tmp_path, monkeypatch):
    for seed, (split, n) in enumerate((("train", 300), ("val", 100), ("test", 120))):
        _write(tmp_path, split, n, seed)
    full = compat.candidates()
    monkeypatch.setattr(compat, "candidates", lambda: {k: v[:1] for k, v in full.items()})
    report = compat.train(tmp_path, log=lambda _: None)
    chosen = report["models"][report["chosen"]]
    assert chosen["test"]["roc_auc"] > 0.9
    low, high = chosen["test_auc_95"]
    assert low < chosen["test"]["roc_auc"] < high
    assert next(iter(report["importance"])) == "signal"
    assert abs(report["models"]["pre-score rule"]["test"]["roc_auc"] - 0.5) < 0.15  # noise here
    # the best family by validation is the one that is saved
    assert report["chosen"] == max((k for k in report["models"] if k != "pre-score rule"),
                                   key=lambda k: report["models"][k]["val_auc"])
    saved = joblib.load(tmp_path / "models" / "compat.joblib")
    assert saved["features"] == ["signal", "noise", "prescore"]
    json.loads((tmp_path / "models" / "compat.json").read_text(encoding="utf-8"))
