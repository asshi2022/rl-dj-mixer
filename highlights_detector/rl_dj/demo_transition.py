"""Produce a smooth transition between two tracks via random search.

Usage:
    venv/Scripts/python.exe -m highlights_detector.rl_dj.demo_transition A.mp3 B.mp3
"""
from __future__ import annotations

import sys

import soundfile as sf

from highlights_detector import build_analyzer
from .optimizer import random_search
from .segments import build_lane_segments

SR = 22050


def main(path_a: str, path_b: str, n_samples: int = 200) -> None:
    analyzer = build_analyzer()
    cand_a = analyzer.analyze(path_a)
    cand_b = analyzer.analyze(path_b)

    exit_times = [c.time for c in cand_a[:5]]
    entry_times = [c.time for c in cand_b[:5]]
    exit_scores = [float(c.score) for c in cand_a[:5]]
    entry_scores = [float(c.score) for c in cand_b[:5]]

    segs_a, bpm_a = build_lane_segments(path_a, exit_times, SR)
    segs_b, bpm_b = build_lane_segments(path_b, entry_times, SR)

    # random_search samples exit/entry indices; give it the full candidate lists by
    # rendering against the chosen index's segment via closures is out of scope here,
    # so search over the best single exit/entry pair for the demo:
    best = random_search(
        segs_a[0], segs_b[0], bpm_a, bpm_b, SR,
        entry_scores=entry_scores[:1], exit_scores=exit_scores[:1],
        n_samples=n_samples, seed=0, save_root="experiments",
    )
    sf.write("transition_best.wav", best.mix, SR)
    print("best final_reward:", round(best.reward, 3))
    print("metrics:", {k: round(v, 3) for k, v in best.metrics.items()})
    print("wrote transition_best.wav and experiments/*")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
