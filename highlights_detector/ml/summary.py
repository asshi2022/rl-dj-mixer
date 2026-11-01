"""Collect the numbers of all experiments into ``trained/results.json`` for the web page.

    python -m highlights_detector.ml.summary
"""
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from .dataset import read_csv
from .serve import TRAINED, export
from .store import ML_ROOT

VARIANT = re.compile(r"agent (.+)_(\d+)(, foreign context)?$")


def methods_by_variant(methods: dict) -> dict:
    """Agent seeds averaged: name -> {reward, seeds, gap_closed, beats_dj_rules, reward_95}."""
    groups: dict[str, list] = {}
    out = {}
    for name, m in methods.items():
        found = VARIANT.match(name)
        if found:
            groups.setdefault(f"agent {found[1]}{found[3] or ''}", []).append(m)
        else:
            out[name] = {**m, "seeds": None}
    for name, seeds in groups.items():
        rewards = [m["reward"] for m in seeds]
        out[name] = {"reward": float(np.mean(rewards)), "seeds": rewards, "reward_95": None,
                     **{k: float(np.mean([m[k] for m in seeds]))
                        for k in ("gap_closed", "beats_dj_rules")}}
    return out


def curves(folder: Path) -> dict[str, list]:
    """variant_seed -> [[recipes used, validation reward], ...]."""
    out = {}
    for file in sorted(folder.glob("*/curve.csv")):
        with open(file, encoding="utf-8", newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["val_reward"] not in ("", "nan")]
        out[file.parent.name] = [[int(r["recipes"]), round(float(r["val_reward"]), 4)] for r in rows]
    return out


def collect(root: Path = ML_ROOT, chosen_agent: str = "") -> dict:
    index, rejected = read_csv(root / "index.csv"), read_csv(root / "rejected.csv")
    compat = json.loads((root / "models" / "compat.json").read_text(encoding="utf-8"))
    agent = json.loads((root / "models" / "agent.json").read_text(encoding="utf-8"))
    extra_file = root / "models" / "extra.json"
    thin = lambda v: [round(float(x), 4) for x in np.asarray(v)[np.unique(  # noqa: E731
        np.linspace(0, len(v) - 1, 120).astype(int))]]
    for m in compat["models"].values():
        m["roc"] = [thin(axis) for axis in m["roc"]]
    return {
        "dataset": {"tracks": len(index), "rejected": len(rejected),
                    "artists": len({r["artist"] for r in index}),
                    "split": Counter(r["split"] for r in index),
                    "genres": Counter(r["genre_top"] for r in index)},
        "classifier": {k: compat[k] for k in ("chosen", "n", "positive_share", "threshold_reward",
                                              "models")}
        | {"importance": dict(list(compat["importance"].items())[:10])},
        "agent": {"chosen": chosen_agent, "pairs": agent["pairs"],
                  "methods": methods_by_variant(agent["methods"]),
                  "curves": curves(root / "models" / "agent")},
        "extra": json.loads(extra_file.read_text(encoding="utf-8")) if extra_file.exists() else None,
    }


def main() -> None:
    chosen = export()
    out = collect(chosen_agent=chosen)
    (TRAINED / "results.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"exported agent {chosen}; results in {TRAINED / 'results.json'}")


if __name__ == "__main__":
    main()
