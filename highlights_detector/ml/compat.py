"""M1: will this pair of tracks give a good transition? Binary classifier on pair features.

Label: the best of 30 random recipes beats the training median of that value. The label comes
from our reward formula, so the scores measure agreement with the formula, not with listeners.

    python -m highlights_detector.ml.compat
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .pairs import rewards
from .store import ML_ROOT


def candidates(seed: int = 0) -> dict[str, list]:
    """Model families with a small grid each; the grid is chosen on the validation split."""
    return {
        "logistic regression": [make_pipeline(StandardScaler(), LogisticRegression(
            C=c, max_iter=2000)) for c in (0.01, 0.1, 1.0)],
        "random forest": [RandomForestClassifier(
            400, min_samples_leaf=m, max_features=f, random_state=seed, n_jobs=-1)
            for m in (2, 5, 15) for f in ("sqrt", 0.4)],
        "gradient boosting": [HistGradientBoostingClassifier(
            learning_rate=lr, max_leaf_nodes=n, l2_regularization=1.0, max_iter=400,
            early_stopping=True, random_state=seed) for lr in (0.03, 0.1) for n in (7, 15)],
        "neural network": [make_pipeline(StandardScaler(), MLPClassifier(
            h, alpha=a, early_stopping=True, max_iter=500, random_state=seed))
            for h in ((32,), (64, 32)) for a in (1e-3, 1e-1)],
    }


def load(root: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """(features of the best candidate, best reward, track ids, names)."""
    d = np.load(root / f"pairs_{split}.npz")
    best = np.nanmax(rewards(d), axis=1)
    ok = np.isfinite(best)
    return d["x"][ok, 0], best[ok], d["pairs"][ok], [str(n) for n in d["names"]]


def scores(y, p, threshold: float = 0.5) -> dict:
    hat = p >= threshold
    return {"accuracy": accuracy_score(y, hat), "precision": precision_score(y, hat, zero_division=0),
            "recall": recall_score(y, hat), "f1": f1_score(y, hat), "roc_auc": roc_auc_score(y, p),
            "confusion": confusion_matrix(y, hat).tolist()}


def interval(y, p, pairs, n: int = 1000, seed: int = 0) -> list[float]:
    """95 % interval of the ROC-AUC, resampling tracks A (pairs of one track are related)."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(pairs[:, 0] == t) for t in np.unique(pairs[:, 0])]
    values = []
    for _ in range(n):
        i = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
        if 0 < y[i].sum() < len(i):
            values.append(roc_auc_score(y[i], p[i]))
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def train(root: Path = ML_ROOT, log=print) -> dict:
    (xt, rt, _, names), (xv, rv, _, _), (xs, rs, ps, _) = (load(root, s) for s in
                                                           ("train", "val", "test"))
    cut = float(np.median(rt))
    yt, yv, ys = rt > cut, rv > cut, rs > cut
    report = {"threshold_reward": cut, "features": names, "n": [len(yt), len(yv), len(ys)],
              "positive_share": [float(y.mean()) for y in (yt, yv, ys)], "models": {}}
    best = None
    for family, grid in candidates().items():
        fitted = [(roc_auc_score(yv, m.fit(xt, yt).predict_proba(xv)[:, 1]), m) for m in grid]
        auc, model = max(fitted, key=lambda t: t[0])
        p = model.predict_proba(xs)[:, 1]
        fpr, tpr, _ = roc_curve(ys, p)
        report["models"][family] = {"val_auc": auc, "test": scores(ys, p),
                                    "test_auc_95": interval(ys, p, ps),
                                    "roc": [fpr.tolist(), tpr.tolist()]}
        log(f"M1 {family}: val AUC {auc:.3f}, test AUC {report['models'][family]['test']['roc_auc']:.3f}")
        if best is None or auc > best[0]:
            best = (auc, family, model)
    # no learning: the hand-written pre-score, threshold = its training median
    k = names.index("prescore")
    fpr, tpr, _ = roc_curve(ys, xs[:, k])
    report["models"]["pre-score rule"] = {
        "val_auc": roc_auc_score(yv, xv[:, k]), "test": scores(ys, xs[:, k], np.median(xt[:, k])),
        "test_auc_95": interval(ys, xs[:, k], ps), "roc": [fpr.tolist(), tpr.tolist()]}
    report["chosen"] = best[1]  # by validation, never by test
    from sklearn.inspection import permutation_importance
    imp = permutation_importance(best[2], xv, yv, scoring="roc_auc", n_repeats=20, random_state=0)
    report["importance"] = dict(sorted(zip(names, imp.importances_mean.tolist()),
                                       key=lambda t: -t[1]))
    out = root / "models"
    out.mkdir(exist_ok=True)
    joblib.dump({"model": best[2], "features": names, "threshold_reward": cut},
                out / "compat.joblib")
    (out / "compat.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    log(f"M1 chosen: {best[1]}")
    return report


if __name__ == "__main__":
    train()
