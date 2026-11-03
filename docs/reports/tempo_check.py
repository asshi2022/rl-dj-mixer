"""How often a beat-matchable test pair is really beat-matched, per method.
python docs/reports/tempo_check.py  (after ml.extra_tests; used by report 3)"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))
from highlights_detector.ml.actions import decode  # noqa: E402
from highlights_detector.ml.store import ML_ROOT, StoredTrack, pair_context  # noqa: E402
from highlights_detector.rl_dj.render import plan_spans  # noqa: E402

log = np.load(ML_ROOT / "pairs_test.npz")
pairs, combos, recipes = log["pairs"], log["combos"], log["actions"]
reward = log["metrics"][..., list(log["metric_names"]).index("final_reward")]
greedy = np.load(ML_ROOT / "models" / "extra.npz")["actions"]
greedy[np.arange(len(greedy)), 1] = combos[np.arange(len(greedy)), greedy[:, 0], 1]
greedy[:, 0] = combos[np.arange(len(greedy)), greedy[:, 0], 0]
tracks = {t: StoredTrack(ML_ROOT / "tracks" / str(t)) for t in np.unique(pairs)}
METHODS = ("random", "best of 30 random", "crossfade", "DJ rules", "agent")
matched, bars = {m: [] for m in METHODS}, {m: [] for m in METHODS}
gap, n = [], 0
for k, (a, b) in enumerate(pairs):
    ctx = pair_context(tracks[a], tracks[b])
    if not ctx.beatmatched:
        continue
    n += 1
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
(Path(__file__).parent / "facts_tempo.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
