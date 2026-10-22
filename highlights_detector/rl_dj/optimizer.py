from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .experiments import save_experiment
from .recipe import Recipe
from .render import RenderResult, render
from .reward import evaluate


@dataclass
class Best:
    recipe: Recipe
    metrics: dict
    mix: np.ndarray
    reward: float
    result: RenderResult
    top: list  # list[tuple[float, np.ndarray, dict]], sorted best-first


def random_search(a_lanes, b_lanes, bpm_a, bpm_b, sr, entry_scores, exit_scores,
                  n_samples, seed=0, save_root=None, top_n=3) -> Best:
    rng = np.random.default_rng(seed)
    best = None
    top = []  # (reward, mix, metrics), kept sorted best-first, length <= top_n
    for _ in range(n_samples):
        recipe = Recipe.random(rng, len(exit_scores), len(entry_scores))
        result = render(recipe, a_lanes, b_lanes, bpm_a, bpm_b, sr)
        metrics = evaluate(result, recipe, entry_scores[recipe.entry_choice])
        if save_root is not None:
            save_experiment(save_root, recipe, metrics, result.mix, sr)
        reward = metrics["final_reward"]
        top.append((reward, result.mix, metrics))
        top.sort(key=lambda t: t[0], reverse=True)
        del top[top_n:]
        if best is None or reward > best.reward:
            best = Best(recipe=recipe, metrics=metrics, mix=result.mix,
                        reward=reward, result=result, top=top)
    return best
