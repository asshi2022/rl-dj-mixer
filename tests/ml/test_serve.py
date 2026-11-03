import csv
import json

import joblib
import numpy as np
import pytest
import torch

from highlights_detector.ml import serve
from highlights_detector.ml.features import combo_features, pair_features
from highlights_detector.ml.policy import Policy
from highlights_detector.rl_dj.recipe import Recipe
from tests.rl_dj.conftest import track_factory  # noqa: F401


@pytest.fixture
def pair(track_factory):
    return track_factory(name="a", bpm=120.0), track_factory(name="b", bpm=122.0)


def _save_policy(folder, ctx, val_reward=1.0, seed=0):
    folder.mkdir(parents=True, exist_ok=True)
    _, names = combo_features(ctx, [(0, 0)])
    torch.manual_seed(seed)
    torch.save({"state": Policy(len(names)).state_dict(), "names": names, "update": 0,
                "val_reward": val_reward}, folder / "policy.pt")


def test_agent_gives_valid_repeatable_recipes(pair, tmp_path):
    ctx = serve.light_context(*pair)
    _save_policy(tmp_path, ctx)
    one, many = serve.Agent(tmp_path)(ctx), serve.Agent(tmp_path, tries=5)(ctx)
    assert len(one) == 1 and len(many) == 5 and all(isinstance(r, Recipe) for r in many)
    assert many[0] == one[0] and serve.Agent(tmp_path, tries=5)(ctx) == many
    for r in many:
        assert r.exit_choice < len(pair[0].exits) and r.entry_choice < len(pair[1].entries)


class ByTempoGap:
    def __init__(self, column):
        self.column = column

    def predict_proba(self, x):
        p = 1 / (1 + x[:, self.column])
        return np.stack([1 - p, p], axis=1)


def test_suggestions_are_ranked_and_skip_the_track_itself_and_nd(track_factory, tmp_path):
    a = track_factory(name="a", bpm=120.0)
    others = {"1": ("near", 121.0, "Attribution"), "2": ("far", 133.0, "Attribution"),
              "3": ("nd", 120.0, "Attribution-NonCommercial-NoDerivatives 4.0")}
    rows = [{"track_id": "0", "title": "itself", "license": "Attribution"}]
    tracks = {"0": a}
    for tid, (name, bpm, licence) in others.items():
        tracks[tid] = track_factory(name=name, bpm=bpm)
        rows.append({"track_id": tid, "title": name, "license": licence})
    for tid, t in tracks.items():
        folder = tmp_path / "tracks" / tid
        folder.mkdir(parents=True)
        (folder / "track.json").write_text(json.dumps({"analysis": t.to_json()}))
    with open(tmp_path / "index.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    _, names = pair_features(serve.light_context(a, a), [(0, 0)])
    joblib.dump({"model": ByTempoGap(names.index("tempo_gap")), "features": names},
                tmp_path / "compat.joblib")
    found = serve.Suggester(tmp_path, tmp_path).after(a)
    assert [t["title"] for t in found] == ["near", "far"]
    assert found[0]["chance"] > found[1]["chance"]


class AlwaysSure:
    def predict_proba(self, x):
        return np.tile([0.0, 1.0], (len(x), 1))


def test_among_equal_suggestions_a_close_tempo_comes_first(track_factory, tmp_path):
    a = track_factory(name="a", bpm=120.0)
    _, names = pair_features(serve.light_context(a, a), [(0, 0)])
    joblib.dump({"model": AlwaysSure(), "features": names}, tmp_path / "compat.joblib")
    (tmp_path / "index.csv").write_text("track_id,license\n", encoding="utf-8")
    suggester = serve.Suggester(tmp_path, tmp_path)
    suggester.tracks = [({"title": t}, track_factory(name=t, bpm=bpm))
                        for t, bpm in (("far", 150.0), ("near", 122.0))]
    assert [t["title"] for t in suggester.after(a)] == ["near", "far"]


def test_export_takes_the_best_agent_on_validation(pair, tmp_path):
    ctx = serve.light_context(*pair)
    for name, value in (("critic_0", 1.0), ("awr+ppo_1", 3.0), ("awr_0", None)):
        _save_policy(tmp_path / "models" / "agent" / name, ctx, value, seed=len(name))
    (tmp_path / "models" / "compat.joblib").write_bytes(b"x")
    assert serve.export(tmp_path, tmp_path / "out") == "awr+ppo_1"
    assert (tmp_path / "out" / "compat.joblib").exists()
    serve.Agent(tmp_path / "out")(ctx)
