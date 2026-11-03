import csv

import numpy as np
import torch

from highlights_detector.ml import critic, train_agent
from highlights_detector.ml.policy import Policy, to_recipes


def test_fader_positions_follow_the_recipe():
    action = torch.zeros(1, 44, dtype=torch.long)
    action[0, 4::5], action[0, 5::5] = 2, 6  # every lane fades from 2/8 to 6/8
    fader = critic.describe(action)[0, -8 * 8:].view(8, 8)[0]
    np.testing.assert_allclose(fader, [0, 0, 0.125, 0.375, 0.625, 0.875, 1, 1])


class _ToyEnv:
    """16-bar transitions are the best when feature 0 is positive, 4-bar ones otherwise."""

    def __init__(self, x):
        self.x = x

    def step_aside(self, log):
        pass

    def reward(self, pair, length):
        return 3.0 * (length == (2 if self.x[pair, 0, 0] > 0 else 0))

    def evaluate(self, tasks):
        out = []
        for a, _, vectors in tasks:
            m = np.zeros((len(vectors), 13), np.float32)
            m[:, -1] = [self.reward(int(a), v[2]) for v in vectors]
            out.append(m)
        return out


def test_agent_learns_from_the_critic_and_saves_the_best(tmp_path):
    torch.manual_seed(0)
    n = 300
    x = torch.randn(n, 4, 10)
    x[:, :, 0] = x[:, :1, 0]
    mask = torch.ones(n, 4, dtype=torch.bool)
    env = _ToyEnv(x.numpy())
    combos = np.empty(n, dtype=object)
    for k in range(n):
        combos[k] = [(0, 0), (1, 0), (2, 1), (3, 2)]
    policy = Policy(10)
    metrics, actions = np.zeros((n, 6, 13), np.float32), np.zeros((n, 6, 44), np.int8)
    for j in range(6):
        actions[:, j] = to_recipes(policy.act(x, mask), combos)
        metrics[:, j, -1] = [env.reward(k, actions[k, j, 2]) for k in range(n)]
    data = {"x": x.numpy(), "mask": mask.numpy(), "combos": combos, "names": ["f"] * 10,
            "pairs": np.array([(k, k) for k in range(n)]), "actions": actions, "metrics": metrics}
    critic.train(policy, env, data, data, data, tmp_path, 0, log=lambda _: None, rounds=1,
                 pairs=100, first_steps=300, steps=100, batch=64, epochs=60)
    best = train_agent.load_policy(tmp_path / "policy.pt")
    want = np.where(x[:, 0, 0] > 0, 2, 0)
    assert (best.act(x, mask, greedy=True)[:, 2].numpy() == want).mean() > 0.9
    rows = list(csv.DictReader(open(tmp_path / "curve.csv")))
    assert [r["recipes"] for r in rows] == ["0", "400"] and rows[1]["val_reward"]
