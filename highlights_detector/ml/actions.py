"""Recipes as vectors of 44 integers (what the agent outputs) and the simple baselines."""
from __future__ import annotations

import numpy as np

from ..rl_dj.keys import camelot_distance, shift_camelot
from ..rl_dj.optimizer import pair_prescore
from ..rl_dj.recipe import (EQ_LEVELS_DB, FADE_STEPS, KEY_SHIFTS, LANES, LENGTH_CHOICES,
                            LaneSetting, Recipe)

SIDES = ("a", "b")
LANE_FIELDS = 5  # fade start, fade end, low, mid, high EQ
HEAD = 4  # exit, entry, length, key shift
ACTION_SIZE = HEAD + len(SIDES) * len(LANES) * LANE_FIELDS
TOP_PAIRS = 4  # the (exit, entry) pairs with the best pre-score are considered
FLAT = EQ_LEVELS_DB.index(0.0)


def encode(r: Recipe) -> np.ndarray:
    out = [r.exit_choice, r.entry_choice, LENGTH_CHOICES.index(r.length_bars),
           KEY_SHIFTS.index(r.key_shift)]
    for side in (r.a_lanes, r.b_lanes):
        for lane in LANES:
            s = side[lane]
            out += [int(round(s.fade_start * FADE_STEPS)), int(round(s.fade_end * FADE_STEPS)),
                    *(EQ_LEVELS_DB.index(v) for v in (s.eq_low, s.eq_mid, s.eq_high))]
    return np.array(out, dtype=np.int8)


def decode(v) -> Recipe:
    v = [int(x) for x in v]
    sides = []
    pos = HEAD
    for _ in SIDES:
        lanes = {}
        for lane in LANES:
            k, j, lo, mid, hi = v[pos:pos + LANE_FIELDS]
            lanes[lane] = LaneSetting(EQ_LEVELS_DB[lo], EQ_LEVELS_DB[mid], EQ_LEVELS_DB[hi],
                                      k / FADE_STEPS, j / FADE_STEPS)
            pos += LANE_FIELDS
        sides.append(lanes)
    return Recipe(v[0], v[1], LENGTH_CHOICES[v[2]], KEY_SHIFTS[v[3]], *sides)


def top_pairs(ctx, k: int = TOP_PAIRS) -> list[tuple[int, int]]:
    """The k best (exit, entry) pairs by the cheap pre-score, best first."""
    ranked = sorted(((pair_prescore(ctx, i, j), i, j) for i in range(len(ctx.a.exits))
                     for j in range(len(ctx.b.entries))), key=lambda t: (-t[0], t[1], t[2]))
    return [(i, j) for _, i, j in ranked[:k]]


def random_action(rng: np.random.Generator, pairs) -> np.ndarray:
    """The search's proposal distribution."""
    i, j = pairs[int(rng.integers(len(pairs)))]
    v = encode(Recipe.random(rng, 1, 1))
    v[0], v[1] = i, j
    return v


def _action(i, j, bars, shift, a: dict, b: dict) -> np.ndarray:
    def lanes(fades, flat=FLAT):
        return [x for lane in LANES for x in (*fades[lane], flat, flat, flat)]
    return np.array([i, j, LENGTH_CHOICES.index(bars), KEY_SHIFTS.index(shift),
                     *lanes(a), *lanes(b)], dtype=np.int8)


def crossfade(ctx) -> np.ndarray:
    """What an ordinary player does: the latest exit, the first entry, one fade for all."""
    i = max(range(len(ctx.a.exits)), key=lambda k: ctx.a.exits[k].bar)
    j = min(range(len(ctx.b.entries)), key=lambda k: ctx.b.entries[k].bar)
    whole = {lane: (0, FADE_STEPS) for lane in LANES}
    return _action(i, j, 8, 0, whole, whole)


def dj_rules(ctx) -> np.ndarray:
    """Textbook DJ blend: best phrase pair, compatible key, 8 bars, bass swap in the middle,
    A's vocal gone before B's comes in."""
    i, j = top_pairs(ctx, 1)[0]
    shift = min(KEY_SHIFTS, key=lambda s: (
        camelot_distance(ctx.a.camelot, shift_camelot(ctx.b.camelot, s)), abs(s)))
    a = {"vocals": (0, 4), "drums": (4, 8), "bass": (3, 4), "other": (2, 8)}
    b = {"vocals": (4, 8), "drums": (0, 4), "bass": (4, 5), "other": (0, 6)}
    return _action(i, j, 8, shift, a, b)
