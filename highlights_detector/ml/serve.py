"""The trained models for the application: the agent's recipes and next-track suggestions.

``trained/`` holds what the application needs (``export`` copies it from ``data/ml/models``);
without it the mixer falls back to the random search.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np

from ..rl_dj.beatgrid import beatmatchable, fold_tempo
from ..rl_dj.recipe import Recipe
from ..rl_dj.render import PairContext
from ..rl_dj.track_analysis import SEARCH_SR, TrackAnalysis
from .actions import TOP_PAIRS, decode, top_pairs
from .dataset import read_csv
from .features import combo_features, pair_features
from .store import ML_ROOT

TRAINED = Path(__file__).parent / "trained"


def no_derivatives(licence: str) -> bool:
    """Licences that forbid publishing a mix: it is a derivative work."""
    return "noderiv" in re.sub(r"\W", "", licence.casefold())


def light_context(a: TrackAnalysis, b: TrackAnalysis) -> PairContext:
    """A pair without audio: enough for the features."""
    m, ratio = fold_tempo(a.bpm, b.bpm)
    return PairContext(a=a, b=b, sr=SEARCH_SR, m=float(m), ratio=float(ratio),
                       beatmatched=beatmatchable(ratio), a_lanes=None, b_lanes=None)


class Agent:
    """Recipes of the trained policy. ``tries`` = 1: its single most likely recipe; more:
    also samples from the policy, for the caller to render and compare."""

    def __init__(self, folder: Path = TRAINED, tries: int = 1, seed: int = 0):
        from .train_agent import load_policy  # torch

        self.policy, self.tries, self.seed = load_policy(Path(folder) / "policy.pt"), tries, seed

    def __call__(self, ctx: PairContext) -> list[Recipe]:
        import torch

        from .policy import to_recipes

        combos = top_pairs(ctx)
        row, _ = combo_features(ctx, combos)
        x = np.zeros((1, TOP_PAIRS, row.shape[1]), np.float32)
        x[0, :len(row)] = row
        x, mask = torch.as_tensor(x), torch.arange(TOP_PAIRS)[None] < len(row)
        more = self.tries - 1
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            action = [self.policy.act(x, mask, greedy=True)]
            if more:
                action.append(self.policy.act(x.expand(more, -1, -1), mask.expand(more, -1)))
        vectors = to_recipes(torch.cat(action), [combos] * self.tries)
        return [decode(v) for v in vectors]


class Suggester:
    """Which prepared tracks go well after a given one, by the compatibility classifier."""

    def __init__(self, folder: Path = TRAINED, root: Path = ML_ROOT):
        import joblib

        saved = joblib.load(Path(folder) / "compat.joblib")
        self.model, self.features = saved["model"], saved["features"]
        self.tracks = []
        for row in read_csv(Path(root) / "index.csv"):
            if no_derivatives(row["license"]):
                continue
            file = Path(root) / "tracks" / row["track_id"] / "track.json"
            meta = json.loads(file.read_text(encoding="utf-8"))
            self.tracks.append((row, TrackAnalysis.from_json(meta["analysis"])))

    def after(self, a: TrackAnalysis, limit: int = 20) -> list[dict]:
        """The dataset's best continuations of ``a``: index rows plus ``chance`` (0..1)."""
        rows, x = [], []
        for row, b in self.tracks:
            if Path(b.path).resolve() == Path(a.path).resolve() or not b.entries:
                continue
            ctx = light_context(a, b)
            values, names = pair_features(ctx, top_pairs(ctx, 1))
            if names != self.features:
                raise RuntimeError("the classifier was trained on other features")
            rows.append((row, b, ctx.beatmatched))
            x.append(values)
        if not rows:
            return []
        chance = self.model.predict_proba(np.array(x))[:, 1]
        # the chance says little about tempo: among equals, songs that can be beat-matched first
        order = sorted(range(len(rows)), key=lambda k: (-min(0.99, round(chance[k], 2)), not rows[k][2],
                                                        -chance[k]))[:limit]
        return [{**rows[k][0], "path": rows[k][1].path, "chance": float(chance[k])}
                for k in order]


def export(root: Path = ML_ROOT, folder: Path = TRAINED) -> str:
    """Copy the classifier and the agent that did best on the validation split."""
    import torch

    models = Path(root) / "models"
    scores = {}
    for file in sorted((models / "agent").glob("*/policy.pt")):
        value = torch.load(file, map_location="cpu", weights_only=True)["val_reward"]
        if value is not None:
            scores[file] = value
    best = max(scores, key=scores.get)
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(best, folder / "policy.pt")
    shutil.copyfile(models / "compat.joblib", folder / "compat.joblib")
    return best.parent.name
