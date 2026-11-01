"""Checks of the exported agent on the test split that the night run does not make.

    python -m highlights_detector.ml.extra_tests

- best of k recipes sampled from the agent against best of k random ones;
- paired differences between the methods with bootstrap intervals;
- what the agent decides (lengths, key shifts, fades) and how long a decision takes.
"""
from __future__ import annotations

import json
import time

import numpy as np

from .env import REWARD, Env
from .pairs import rewards
from .serve import TRAINED
from .store import ML_ROOT
from .train_agent import _combos_as_objects, load_log, load_policy, run_policy

TRIES = (1, 2, 5, 10, 20, 30)


def best_of(r: np.ndarray, ks=TRIES) -> dict[int, float]:
    """Expected maximum of k different tries, averaged over the pairs. ``r``: (pairs, tries).

    Exact over all subsets: the j-th smallest of n values is the maximum of a random
    k-subset with probability C(j-1, k-1) / C(n, k)."""
    from math import comb

    out = {}
    for k in ks:
        means = []
        for row in r:
            v = np.sort(row[np.isfinite(row)])
            n = len(v)
            if n >= k:
                p = np.array([comb(j, k - 1) / comb(n, k) for j in range(n)])
                means.append(float(p @ v))
        out[k] = float(np.mean(means))
    return out


def paired(x: np.ndarray, y: np.ndarray, groups: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    """Mean of x - y with a 95 % interval; whole groups (tracks A) are resampled."""
    d = x - y
    ok = np.isfinite(d)
    d, groups = d[ok], groups[ok]
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    draws = [d[np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])]
             .mean() for _ in range(n)]
    return {"difference": float(d.mean()), "interval_95": [float(v) for v in
            np.percentile(draws, [2.5, 97.5])], "share_better": float((d > 0).mean())}


def main() -> None:
    d = _combos_as_objects(load_log(ML_ROOT, "test"))
    policy = load_policy(TRAINED / "policy.pt")
    idx = np.arange(len(d["pairs"]))
    import torch

    torch.manual_seed(0)
    with Env(ML_ROOT) as env:
        greedy, _, _, action, _ = run_policy(policy, env, d, idx, greedy=True)
        sampled, *_ = run_policy(policy, env, d, idx, greedy=False, per_pair=30)
    t0 = time.perf_counter()
    for k in range(100):
        policy.act(torch.as_tensor(d["x"][k:k + 1]), torch.as_tensor(d["mask"][k:k + 1]), True)
    decision_ms = (time.perf_counter() - t0) * 10
    groups = d["pairs"][:, 0]
    agent = greedy[:, 0]
    others = {"DJ rules": d["dj_rules"][:, REWARD], "crossfade": d["crossfade"][:, REWARD],
              "one random recipe": np.nanmean(rewards(d), axis=1),
              "best of 30 random": np.nanmax(rewards(d), axis=1)}
    report = {
        "pairs": len(idx), "agent": float(np.nanmean(agent)), "decision_ms": decision_ms,
        "best_of_agent": best_of(sampled), "best_of_random": best_of(rewards(d)),
        "agent_minus": {name: paired(agent, v, groups) for name, v in others.items()},
        "agent30_minus_best30": paired(np.nanmax(sampled, axis=1), others["best of 30 random"],
                                       groups),
    }
    models = ML_ROOT / "models"
    (models / "extra.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    np.savez(models / "extra.npz", greedy=agent, sampled=sampled, actions=action.numpy(),
             **{k.replace(" ", "_"): v for k, v in others.items()})
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
