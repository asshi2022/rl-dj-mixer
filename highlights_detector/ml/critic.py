"""The agent with a learned critic: the main way the agent is trained.

PPO alone learns slowly here: one noisy reward is shared by 44 decisions, and rendering gives
only about 18 rewards a second.  A critic (small networks that predict the reward of a recipe
for a pair) is cheap to ask, so:

1. the critic is fitted on the reward log of random recipes;
2. the policy improves by policy gradient on millions of imagined recipes the critic scores;
3. the agent's recipes for new pairs are rendered, their true rewards go to the log, the critic
   is fitted again and step 2 is repeated.  This corrects the critic where the agent goes.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import one_hot

from ..rl_dj.recipe import EQ_LEVELS_DB, FADE_STEPS, KEY_SHIFTS, LENGTH_CHOICES
from .policy import N_LANES, Policy

MEMBERS = 3  # networks in the critic
CAUTION = 0.5  # the critic's score = mean - CAUTION * disagreement of its members
IMAGINED = 8  # recipes per pair in an imagined batch
CFG = dict(rounds=6, pairs=400, per_pair=4, first_steps=1500, steps=500, batch=256,
           entropy=0.03, lr=1e-3, epochs=10)


def describe(action: torch.Tensor) -> torch.Tensor:
    """Policy decisions (``Policy.act``) as the critic's input: one-hot choices and the fader
    position of every lane in the middle of each eighth of the transition."""
    lanes = action[:, 4:].view(len(action), N_LANES, 5)
    start, end = lanes[..., 0], lanes[..., 1]
    t = (torch.arange(FADE_STEPS, device=action.device) + 0.5)
    fader = ((t - start[..., None]) / (end - start)[..., None].clamp_min(1)).clamp(0, 1)
    parts = [one_hot(action[:, 2], len(LENGTH_CHOICES)), one_hot(action[:, 3], len(KEY_SHIFTS)),
             one_hot(start, FADE_STEPS).flatten(1), one_hot(end - 1, FADE_STEPS).flatten(1),
             one_hot(lanes[..., 2:], len(EQ_LEVELS_DB)).flatten(1), fader.flatten(1)]
    return torch.cat([p.float() for p in parts], 1)


def _network(n_in: int, hidden: int = 512) -> nn.Module:
    return nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Dropout(0.1),
                         nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(0.1),
                         nn.Linear(hidden, 1))


class Critic:
    """Predicts the reward of a recipe from the chosen combo's features and the recipe."""

    def __init__(self, policy: Policy):
        self.scale = policy._scaled  # same feature scaling as the policy
        self.members: list[nn.Module] = []
        self.mean = self.std = torch.tensor(0.0)

    def inputs(self, x: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """``x``: (b, combos, features), one row per recipe."""
        return torch.cat([self.scale(x[torch.arange(len(x)), action[:, 0]]),
                          describe(action)], 1)

    def fit(self, z: torch.Tensor, reward: torch.Tensor, epochs: int, seed: int) -> None:
        self.mean, self.std = reward.mean(), reward.std()
        y = (reward - self.mean) / self.std
        self.members = []
        for k in range(MEMBERS):
            torch.manual_seed(1000 * seed + k)
            net = _network(z.shape[1])
            opt = torch.optim.AdamW(net.parameters(), weight_decay=1e-2)
            plan = torch.optim.lr_scheduler.OneCycleLR(
                opt, 2e-3, total_steps=epochs * (len(y) // 512 + 1))
            for _ in range(epochs):
                for i in torch.randperm(len(y)).split(512):
                    loss = ((net(z[i]).squeeze(1) - y[i]) ** 2).mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    plan.step()
            self.members.append(net.eval())

    @torch.no_grad()
    def score(self, z: torch.Tensor) -> torch.Tensor:
        p = torch.stack([net(z).squeeze(1) for net in self.members])
        return (p.mean(0) - CAUTION * p.std(0)) * self.std + self.mean


def imagine(policy: Policy, critic: Critic, x, mask, steps: int, batch: int, entropy: float,
            lr: float) -> float:
    """Policy gradient on recipes scored by the critic; returns the last policy entropy."""
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    for _ in range(steps):
        i = torch.randint(len(x), (batch,)).repeat_interleave(IMAGINED)
        with torch.no_grad():
            action = policy.act(x[i], mask[i])
        r = critic.score(critic.inputs(x[i], action)).view(batch, IMAGINED)
        others = (r.sum(1, keepdim=True) - r) / (IMAGINED - 1)
        logp, h = policy.log_prob(x[i], mask[i], action)
        loss = -((r - others).view(-1) * logp).mean() - entropy * h.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
    return float(h.mean())


def train(policy: Policy, env, logged: dict, fresh: dict, val: dict, folder: Path, seed: int,
          log=print, **overrides) -> None:
    """``fresh``: new training pairs, at least rounds * pairs of them.  The checkpoint with the
    best validation reward is kept in ``folder``."""
    from .pairs import rewards
    from .policy import from_recipes
    from .train_agent import VAL_PAIRS, run_policy

    cfg = {**CFG, **overrides}
    torch.manual_seed(seed)
    r = rewards(logged)
    n, k = r.shape
    action = from_recipes(logged["actions"].reshape(n * k, -1), np.repeat(logged["combos"], k, 0))
    reward = torch.as_tensor(r.reshape(-1))
    critic = Critic(policy)
    z = critic.inputs(torch.as_tensor(logged["x"]).repeat_interleave(k, 0), action)
    ok = torch.isfinite(reward)
    z, reward = z[ok], reward[ok]
    fx, fmask = torch.as_tensor(fresh["x"]), torch.as_tensor(fresh["mask"])
    val_idx = np.arange(min(VAL_PAIRS, len(val["pairs"])))
    best, used, t0 = -np.inf, 0, time.time()
    with open(folder / "curve.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["update", "recipes", "seconds", "train_reward", "val_reward", "entropy",
                         "critic_reward", "critic_correlation"])
        for turn in range(cfg["rounds"] + 1):
            env.step_aside(log)
            critic.fit(z, reward, cfg["epochs"], seed)
            torch.manual_seed(1000 * seed + 100 + turn)
            entropy = imagine(policy, critic, fx, fmask, cfg["steps"] if turn else
                              cfg["first_steps"], cfg["batch"], cfg["entropy"],
                              cfg["lr"] / 2 if turn else cfg["lr"])
            got, *_ = run_policy(policy, env, val, val_idx, greedy=True)
            value = float(np.nanmean(got))
            if value > best:
                best = value
                torch.save({"state": policy.state_dict(), "names": [str(v) for v in val["names"]],
                            "update": turn, "val_reward": best}, folder / "policy.pt")
            row = [turn, used, round(time.time() - t0), "", value, entropy, "", ""]
            if turn < cfg["rounds"]:
                idx = np.arange(turn * cfg["pairs"], (turn + 1) * cfg["pairs"])
                got, x, _, action, _ = run_policy(policy, env, fresh, idx, False, cfg["per_pair"])
                new, true = critic.inputs(x, action), torch.as_tensor(got.reshape(-1))
                ok = torch.isfinite(true)
                new, true = new[ok], true[ok].float()
                guess = critic.score(new)
                row[3], row[6] = float(true.mean()), float(guess.mean())
                row[7] = float(np.corrcoef(guess, true)[0, 1])
                z, reward = torch.cat([z, new]), torch.cat([reward, true])
                used += len(true)
            writer.writerow(row)
            f.flush()
            log(f"agent with critic, seed {seed}: round {turn}, val {value:.3f}, "
                + (f"train {row[3]:.2f}, critic said {row[6]:.2f}, correlation {row[7]:.2f}, "
                   if turn < cfg["rounds"] else "") + f"{time.time() - t0:.0f} s")
