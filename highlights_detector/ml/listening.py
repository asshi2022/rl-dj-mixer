"""Clips for the blind listening test, and its results.

    python -m highlights_detector.ml.listening            # render the clips (about 15 minutes)
    python -m highlights_detector.ml.listening --results  # count the votes

Songs come from the test artists; licences that forbid derivative works are left out. Tempos of
a pair are close enough to match, so the transitions differ in planning, not in the fallback.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from ..rl_dj.optimizer import search
from ..rl_dj.render import PairContext
from ..rl_dj.stitch import render_stitch
from ..rl_dj.track_analysis import PROJECT_ROOT, SEARCH_SR, analyze_track
from ..web.jobs import encode_mp3
from .actions import crossfade, decode, dj_rules
from .dataset import _separate, _song, _Stems, read_csv
from .serve import Agent, light_context, no_derivatives
from .store import ML_ROOT, StoredTrack

FOLDER = PROJECT_ROOT / "data" / "listening"
PAIRS = 12
CONTEXT_BARS = 6  # of each song around the transition
SEARCH_SAMPLES = 120


def choose_pairs(tracks: dict, n: int, seed: int = 0) -> list[tuple[str, str]]:
    """n pairs of close tempo; no song appears twice. ``tracks``: id -> TrackAnalysis."""
    free = [str(t) for t in np.random.default_rng(seed).permutation(sorted(tracks))]
    out = []
    while free and len(out) < n:
        a = free.pop(0)
        b = next((t for t in free if light_context(tracks[a], tracks[t]).beatmatched), None)
        if b is not None:
            free.remove(b)
            out.append((a, b))
    return out


def build(n: int = PAIRS) -> None:
    rows = {r["track_id"]: r for r in read_csv(ML_ROOT / "index.csv")
            if r["split"] == "test" and not no_derivatives(r["license"])}
    pairs = choose_pairs({t: StoredTrack(ML_ROOT / "tracks" / t).analysis for t in rows}, n)
    clips, tmp = FOLDER / "clips", FOLDER / "tmp"
    clips.mkdir(parents=True, exist_ok=True)
    agent, out = Agent(), []
    name = lambda t: f"{rows[t]['artist']} – {rows[t]['title']}"  # noqa: E731
    for k, ids in enumerate(pairs):
        a, b = (analyze_track(str(_song(rows[t])), separator=_Stems(_separate(rows[t], tmp)),
                              cache_dir=None) for t in ids)
        ctx = PairContext.build(a, b, sr=SEARCH_SR)
        best = {"search": search(ctx, n_samples=SEARCH_SAMPLES),
                "agent": search(ctx, recipes=agent(ctx)),
                "dj_rules": search(ctx, recipes=[decode(dj_rules(ctx))]),
                "crossfade": search(ctx, recipes=[decode(crossfade(ctx))])}
        pair = {"id": str(k + 1), "a": name(ids[0]), "b": name(ids[1]), "tracks": ids,
                "licences": [rows[t]["license"] for t in ids], "clips": {},
                "reward": {m: v.reward for m, v in best.items()}}
        for method, found in best.items():
            audio, m = render_stitch(found.recipe, a, b, span="preview", context_bars=CONTEXT_BARS)
            wav = tmp / "clip.wav"
            sf.write(str(wav), audio, m["sr"])
            pair["clips"][method] = f"{k + 1:02d}_{method}.mp3"
            encode_mp3(wav, clips / pair["clips"][method], f"Pair {k + 1}")
        out.append(pair)
        shutil.rmtree(tmp, ignore_errors=True)
        (FOLDER / "pairs.json").write_text(json.dumps({"pairs": out}, ensure_ascii=False, indent=1),
                                           encoding="utf-8")
        print(f"{k + 1}/{len(pairs)}: {pair['a']} -> {pair['b']}, "
              + ", ".join(f"{m} {v:.2f}" for m, v in pair["reward"].items()), flush=True)


def results(votes: list[dict], pairs: list[dict]) -> dict:
    """Agent against each method: wins, losses, ties, two-sided sign test; and how often the
    reward formula agrees with the listeners' choice."""
    from scipy.stats import binomtest

    reward = {p["id"]: p["reward"] for p in pairs}
    out, agree = {}, []
    for v in votes:
        other = v["second"] if v["first"] == "agent" else v["first"]
        row = out.setdefault(other, {"wins": 0, "losses": 0, "ties": 0})
        row["ties" if not v["winner"] else "wins" if v["winner"] == "agent" else "losses"] += 1
        if v["winner"]:
            r = reward[v["pair"]]
            loser = other if v["winner"] == "agent" else "agent"
            if r[v["winner"]] != r[loser]:
                agree.append(r[v["winner"]] > r[loser])
    for row in out.values():
        decided = row["wins"] + row["losses"]
        row["p_value"] = float(binomtest(row["wins"], decided).pvalue) if decided else None
    return {"listeners": len({v["listener"] for v in votes}), "against": out,
            "formula_agrees": float(np.mean(agree)) if agree else None, "decided": len(agree)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", action="store_true")
    p.add_argument("--pairs", type=int, default=PAIRS)
    args = p.parse_args()
    if not args.results:
        build(args.pairs)
    else:
        with open(FOLDER / "votes.csv", encoding="utf-8", newline="") as f:
            votes = list(csv.DictReader(f))
        pairs = json.loads((FOLDER / "pairs.json").read_text(encoding="utf-8"))["pairs"]
        print(json.dumps(results(votes, pairs), indent=1))
