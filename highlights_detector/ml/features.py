"""Numeric description of a pair of tracks, from their analyses only (no audio).

``combo_features``: one row per candidate (exit of A, entry of B), the agent's input.
``pair_features``: one row per pair, the classifier's input.
"""
from __future__ import annotations

import numpy as np

from ..rl_dj.keys import camelot_distance, camelot_score, shift_camelot
from ..rl_dj.optimizer import pair_prescore
from ..rl_dj.recipe import KEY_SHIFTS

A_SPANS = ((-4, 0), (0, 4), (4, 8), (8, 16))  # bars relative to the exit
B_SPANS = ((-16, -8), (-8, -4), (-4, 0), (0, 4))  # bars relative to the drop
PROFILES = ("loudness", "vocal", "bass", "drums")


def _profiles(t) -> dict:
    loud = np.asarray(t.bar_loudness_db, float)
    return {"loudness": np.clip(loud - np.median(loud), -30, 15) / 10.0,
            "vocal": t.bar_vocal, "bass": t.bar_bass, "drums": t.bar_drums}


def _spans(t, bar: int, spans, prefix: str) -> dict:
    out = {}
    for name, y in _profiles(t).items():
        for lo, hi in spans:
            part = y[max(0, bar + lo):max(0, bar + hi)]
            out[f"{prefix}_{name}_{lo}_{hi}"] = float(np.mean(part)) if len(part) else (
                -3.0 if name == "loudness" else 0.0)  # outside the track: silence
    return out


def _global(ctx) -> dict:
    a, b = ctx.a, ctx.b
    dist = [camelot_distance(a.camelot, shift_camelot(b.camelot, s)) for s in KEY_SHIFTS]
    return {
        "bpm_a": a.bpm / 100.0, "bpm_b": b.bpm / 100.0,
        "tempo_gap": min(abs(ctx.ratio - 1.0), 0.5) * 10.0,
        "tempo_sign": float(np.sign(ctx.ratio - 1.0)),
        "beatmatched": float(ctx.beatmatched), "fold": float(np.log2(ctx.m)),
        "minor_a": float(a.mode == "minor"), "minor_b": float(b.mode == "minor"),
        **{f"key_distance_{s:+d}": d / 6.0 for s, d in zip(KEY_SHIFTS, dist)},
        "key_score_best": max(camelot_score(d) for d in dist),
        "loudness_gap": float(np.clip(np.median(b.bar_loudness_db)
                                      - np.median(a.bar_loudness_db), -20, 20)) / 10.0,
        "n_exits": len(a.exits) / 4.0, "n_entries": len(b.entries) / 3.0,
    }


def _combo(ctx, i: int, j: int) -> dict:
    a, b = ctx.a, ctx.b
    ex, en = a.exits[i], b.entries[j]
    return {
        "prescore": pair_prescore(ctx, i, j) / 5.0,
        "exit_score": float(ex.score), "exit_position": ex.time / a.duration,
        "exit_bars_left": min(a.n_bars - ex.bar, 32) / 16.0,
        "entry_score": min(float(en.score), 1.5), "entry_position": en.time / b.duration,
        "entry_bars_before": min(en.bar, 32) / 16.0,
        "entry_vocal": float("vocal" in en.source), "entry_drop": float("drop" in en.source),
        **_spans(a, ex.bar, A_SPANS, "a"), **_spans(b, en.bar, B_SPANS, "b"),
    }


def combo_features(ctx, pairs) -> tuple[np.ndarray, list[str]]:
    shared = _global(ctx)
    rows = [{**shared, **_combo(ctx, i, j)} for i, j in pairs]
    return (np.array([list(r.values()) for r in rows], dtype=np.float32), list(rows[0]))


def pair_features(ctx, pairs) -> tuple[np.ndarray, list[str]]:
    """The best candidate's row (``pairs`` come best first)."""
    x, names = combo_features(ctx, pairs[:1])
    return x[0], names
