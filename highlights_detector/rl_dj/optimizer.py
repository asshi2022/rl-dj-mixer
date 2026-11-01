from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .experiments import save_experiment
from .keys import camelot_distance, camelot_score, shift_camelot
from .pitch import pitch_available
from .recipe import KEY_SHIFTS, Recipe
from .render import VOCAL_STRETCH_LIMIT, PairContext, RenderResult, render_window
from .reward import evaluate

TOP_KEEP = 3
VOCAL_STRETCH_WEIGHT = 1.0


@dataclass
class Best:
    recipe: Recipe
    metrics: dict
    reward: float
    result: RenderResult
    top: list  # list[tuple[reward, Recipe, metrics]]: best per distinct pair, best first


def segment_order(recipe: Recipe) -> tuple:
    """Sort key that puts recipes sharing audio segments next to each other."""
    return (recipe.exit_choice, recipe.entry_choice, recipe.key_shift, recipe.length_bars)


def _mean(x) -> float:
    return float(np.mean(x)) if len(x) else 0.0


def pair_prescore(ctx: PairContext, exit_idx: int, entry_idx: int) -> float:
    """Cheap score of an (exit, entry) pair from the per-bar profiles."""
    a, b = ctx.a, ctx.b
    ex, en = a.exits[exit_idx], b.entries[entry_idx]
    i, j = int(ex.bar), int(en.bar)
    loud_a = _mean(a.bar_loudness_db[i:i + 4])
    loud_b = _mean(b.bar_loudness_db[max(j - 4, 0):j])
    energy_match = 1.0 - float(np.clip(abs(loud_a - loud_b) / 12.0, 0.0, 1.0))
    vocal_clash = _mean(a.bar_vocal[i:i + 4]) * _mean(b.bar_vocal[max(j - 4, 0):j])
    shifts = KEY_SHIFTS if pitch_available() else (0,)
    best_camelot = max(camelot_score(camelot_distance(a.camelot, shift_camelot(b.camelot, s)))
                       for s in shifts)
    score = ex.score + min(en.score, 1.0) + energy_match + best_camelot - vocal_clash
    if ctx.beatmatched:  # a stretched A vocal is faded out early: prefer exits without one
        score -= (VOCAL_STRETCH_WEIGHT * _mean(a.bar_vocal[i:i + 1])
                  * min(1.0, abs(ctx.ratio - 1.0) / VOCAL_STRETCH_LIMIT))
    return float(score)


def search(ctx: PairContext, n_samples: int = 120, top_pairs: int = 4, seed: int = 0,
           save_root=None, progress=None, recipes: list | None = None) -> Best:
    """The best of ``n_samples`` random recipes, or of the given ``recipes``."""
    if recipes is not None:
        n_samples = len(recipes)
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    n_exit, n_entry = len(ctx.a.exits), len(ctx.b.entries)
    if n_exit < 1 or n_entry < 1:
        raise ValueError("both tracks need at least one exit/entry candidate")
    ranked = sorted(((pair_prescore(ctx, i, j), i, j)
                     for i in range(n_exit) for j in range(n_entry)),
                    key=lambda t: (-t[0], t[1], t[2]))
    pairs = [(i, j) for _, i, j in ranked[:max(1, top_pairs)]]
    allow_shift = pitch_available()
    rng = np.random.default_rng(seed)

    if recipes is None:
        recipes = []
        for _ in range(n_samples):
            i, j = pairs[int(rng.integers(len(pairs)))]
            recipe = Recipe.random(rng, n_exit, n_entry, allow_shift=allow_shift)
            recipes.append(replace(recipe, exit_choice=i, entry_choice=j))
    elif not allow_shift:  # no rubberband: B plays at its own key
        recipes = [replace(recipe, key_shift=0) for recipe in recipes]
    # recipes on the same audio segments one after another: the render reuses their EQ bands
    recipes = sorted(recipes, key=segment_order)

    best = None
    best_by_pair: dict = {}
    for k, recipe in enumerate(recipes):
        i, j = recipe.exit_choice, recipe.entry_choice
        result = render_window(recipe, ctx)
        metrics = evaluate(result, recipe, ctx)
        reward = float(metrics["final_reward"])
        if save_root is not None:
            save_experiment(save_root, recipe, metrics, result.mix, ctx.sr)
        cur = best_by_pair.get((i, j))
        if cur is None or reward > cur[0]:
            best_by_pair[(i, j)] = (reward, recipe, metrics)
        if best is None or reward > best.reward:
            best = Best(recipe=recipe, metrics=metrics, reward=reward, result=result, top=[])
        if progress is not None:
            progress((k + 1) / n_samples,
                     f"sample {k + 1}/{n_samples}, best reward {best.reward:.3f}")
    top = sorted(best_by_pair.values(), key=lambda t: t[0], reverse=True)[:TOP_KEEP]
    best.top = top
    return best
