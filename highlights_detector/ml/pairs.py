"""Reward log: random recipes for many pairs. Labels the classifier, warms up the agent.

    python -m highlights_detector.ml.pairs
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np

from .actions import ACTION_SIZE, TOP_PAIRS, crossfade, dj_rules, random_action, top_pairs
from .dataset import read_csv
from .env import METRICS, REWARD, Env
from .features import combo_features
from .store import ML_ROOT, StoredTrack, pair_context

COUNTS = {"train": 2000, "val": 400, "test": 400}
RECIPES = 30
CHUNK = 60  # pairs per saved step: an interrupted run loses at most this many


def sample_pairs(ids: list[str], n: int, rng: np.random.Generator) -> list[tuple[str, str]]:
    """n different ordered pairs of different tracks, every track used about equally."""
    n = min(n, len(ids) * (len(ids) - 1))
    out: dict = {}
    while len(out) < n:
        order = rng.permutation(len(ids))
        for x, y in zip(order, np.roll(order, int(rng.integers(1, len(ids))))):
            if len(out) < n:
                out[(ids[x], ids[y])] = None
    return list(out)


class Pairs:
    """Everything known about the pairs of one split without rendering."""

    def __init__(self, root: Path, pairs: list[tuple[str, str]]):
        self.pairs = pairs
        tracks = {t: StoredTrack(root / "tracks" / t) for p in pairs for t in p}
        self.combos, feats, self.crossfade, self.dj_rules = [], [], [], []
        self.names: list[str] = []
        for a, b in pairs:
            ctx = pair_context(tracks[a], tracks[b])
            combos = top_pairs(ctx)
            x, self.names = combo_features(ctx, combos)
            self.combos.append(combos)
            feats.append(x)
            self.crossfade.append(crossfade(ctx))
            self.dj_rules.append(dj_rules(ctx))
        n, f = len(pairs), len(self.names)
        self.x = np.zeros((n, TOP_PAIRS, f), np.float32)
        self.mask = np.zeros((n, TOP_PAIRS), bool)
        for k, x in enumerate(feats):
            self.x[k, :len(x)] = x
            self.mask[k, :len(x)] = True


def collect(split: str, root: Path = ML_ROOT, count: int | None = None, log=print) -> Path:
    """Write pairs_<split>.npz: pairs, features, actions (n, RECIPES, 44), metrics
    (n, RECIPES, m) and the metrics of the two baselines."""
    out = root / f"pairs_{split}.npz"
    if out.exists():
        log(f"pairs: {out.name} exists")
        return out
    ids = [r["track_id"] for r in read_csv(root / "index.csv") if r["split"] == split]
    seed = ("train", "val", "test").index(split)
    rng = np.random.default_rng(100 + seed)
    data = Pairs(root, sample_pairs(ids, count or COUNTS[split], rng))
    n = len(data.pairs)
    actions = np.zeros((n, RECIPES, ACTION_SIZE), np.int8)
    for k in range(n):
        for r in range(RECIPES):
            actions[k, r] = random_action(rng, data.combos[k])
    partial = root / f"pairs_{split}.partial.npy"
    metrics = np.full((n, RECIPES + 2, len(METRICS)), np.nan, np.float32)
    start = 0
    if partial.exists():
        old = np.load(partial)
        start = len(old)
        metrics[:start] = old
    t0 = time.time()
    with Env(root) as env:
        for s in range(start, n, CHUNK):
            env.step_aside(log)
            chunk = range(s, min(n, s + CHUNK))
            tasks = [(*data.pairs[k], np.concatenate(
                [actions[k], data.crossfade[k][None], data.dj_rules[k][None]])) for k in chunk]
            for k, m in zip(chunk, env.evaluate(tasks)):
                metrics[k] = m
            tmp = partial.with_suffix(".tmp.npy")
            np.save(tmp, metrics[:chunk.stop])
            os.replace(tmp, partial)
            rate = (chunk.stop - start) * (RECIPES + 2) / (time.time() - t0)
            log(f"pairs {split}: {chunk.stop}/{n}, {rate:.1f} recipes/s")
    np.savez(out, pairs=np.array(data.pairs), x=data.x, mask=data.mask,
             combos=np.array([c + [(-1, -1)] * (TOP_PAIRS - len(c)) for c in data.combos]),
             names=np.array(data.names), metric_names=np.array(METRICS), actions=actions,
             metrics=metrics[:, :RECIPES], crossfade=metrics[:, RECIPES],
             dj_rules=metrics[:, RECIPES + 1], crossfade_actions=np.array(data.crossfade),
             dj_rules_actions=np.array(data.dj_rules))
    partial.unlink(missing_ok=True)
    return out


def rewards(data) -> np.ndarray:
    return data["metrics"][:, :, REWARD]


if __name__ == "__main__":
    for name in COUNTS:
        collect(name)
