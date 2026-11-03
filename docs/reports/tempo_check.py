"""Extra numbers of report 3: how often a beat-matchable test pair is really beat-matched, the
agent against the DJ rules per kind of pair, calibration of the classifier.
python docs/reports/tempo_check.py  (after ml.extra_tests)"""
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))
from highlights_detector.ml.actions import decode  # noqa: E402
from highlights_detector.ml.compat import load  # noqa: E402
from highlights_detector.ml.extra_tests import paired  # noqa: E402
from highlights_detector.ml.store import ML_ROOT, StoredTrack, pair_context  # noqa: E402
from highlights_detector.rl_dj.render import plan_spans  # noqa: E402

log = np.load(ML_ROOT / "pairs_test.npz")
pairs, combos, recipes = log["pairs"], log["combos"], log["actions"]
reward = log["metrics"][..., list(log["metric_names"]).index("final_reward")]
extra = np.load(ML_ROOT / "models" / "extra.npz")
greedy = extra["actions"]
greedy[np.arange(len(greedy)), 1] = combos[np.arange(len(greedy)), greedy[:, 0], 1]
greedy[:, 0] = combos[np.arange(len(greedy)), greedy[:, 0], 0]
tracks = {t: StoredTrack(ML_ROOT / "tracks" / str(t)) for t in np.unique(pairs)}
METHODS = ("random", "best of 30 random", "crossfade", "DJ rules", "agent")
matched, bars = {m: [] for m in METHODS}, {m: [] for m in METHODS}
gap, n, close = [], 0, np.zeros(len(pairs), bool)
for k, (a, b) in enumerate(pairs):
    ctx = pair_context(tracks[a], tracks[b])
    if not ctx.beatmatched:
        continue
    n += 1
    close[k] = True
    spans = lambda v: plan_spans(decode(v), ctx.a, ctx.b, ctx.m, True)  # noqa: B023, E731
    every = [spans(v) for v in recipes[k]]
    chosen = {"random": every, "best of 30 random": [every[int(np.nanargmax(reward[k]))]],
              "crossfade": [spans(log["crossfade_actions"][k])],
              "DJ rules": [spans(log["dj_rules_actions"][k])], "agent": [spans(greedy[k])]}
    for m, found in chosen.items():
        matched[m].append(np.mean([s.beatmatched for s in found]))
        bars[m].append(np.mean([s.length_bars for s in found]))
    on = np.array([s.beatmatched for s in every])
    if 0 < on.sum() < len(on):
        gap.append(np.nanmean(reward[k][on]) - np.nanmean(reward[k][~on]))
out = {"pairs": len(pairs), "matchable": n, "matched": {m: float(np.mean(v)) for m, v in matched.items()},
       "bars": {m: float(np.mean(v)) for m, v in bars.items()},
       "both_kinds": len(gap), "reward_matched_minus_fallback": float(np.mean(gap)),
       "gap_se": float(np.std(gap, ddof=1) / np.sqrt(len(gap)))}
with open(ML_ROOT / "index.csv", encoding="utf-8") as f:
    genre = {r["track_id"]: r["genre_top"] for r in csv.DictReader(f)}
first = np.array([genre[str(a)] for a in pairs[:, 0]])
kinds = {"close tempo": close, "far tempo": ~close, **{g: first == g for g in np.unique(first)}}
out["by_kind"] = {str(name): {"pairs": int(m.sum()), "agent": float(extra["greedy"][m].mean()),
                              "rules": float(extra["DJ_rules"][m].mean()),
                              **paired(extra["greedy"][m], extra["DJ_rules"][m], pairs[m, 0])}
                  for name, m in kinds.items()}
best10 = np.nanmax(extra["sampled"][:, :10], axis=1)
out["agent10_minus_random30"] = paired(best10, extra["best_of_30_random"], pairs[:, 0])
out["agent10_minus_rules"] = paired(best10, extra["DJ_rules"], pairs[:, 0])
saved = joblib.load(ROOT / "highlights_detector" / "ml" / "trained" / "compat.joblib")
x, best, *_ = load(ML_ROOT, "test")
p, good = saved["model"].predict_proba(x)[:, 1], best > saved["threshold_reward"]
out["calibration"] = [[lo, hi, int(m.sum()), float(p[m].mean()), float(good[m].mean())]
                      for lo, hi in ((0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01))
                      for m in [(p >= lo) & (p < hi)]]
(Path(__file__).parent / "facts_tempo.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
