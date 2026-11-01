"""M2: the agent's network, a stochastic policy over whole recipes.

One step, no sequence: state = features of the candidate (exit, entry) combos of a pair,
action = 44 discrete decisions, reward = ``evaluate``. The combo is chosen by a shared scorer;
everything else is decided from the chosen combo's embedding.
"""
from __future__ import annotations

import torch
from torch import nn

from ..rl_dj.recipe import EQ_LEVELS_DB, FADE_STEPS, KEY_SHIFTS, LANES, LENGTH_CHOICES
from .actions import SIDES

N_LANES = len(SIDES) * len(LANES)
N_EQ = len(EQ_LEVELS_DB)


class Policy(nn.Module):
    def __init__(self, n_features: int, hidden: int = 128):
        super().__init__()
        self.register_buffer("mean", torch.zeros(n_features))
        self.register_buffer("std", torch.ones(n_features))
        self.body = nn.Sequential(nn.Linear(n_features, hidden), nn.Tanh(),
                                  nn.Linear(hidden, hidden), nn.Tanh())
        self.combo = nn.Linear(hidden, 1)
        self.length = nn.Linear(hidden, len(LENGTH_CHOICES))
        self.shift = nn.Linear(hidden, len(KEY_SHIFTS))
        self.start = nn.Linear(hidden, N_LANES * FADE_STEPS)
        # the end depends on the start: one row of logits per start
        self.end = nn.Linear(hidden, N_LANES * FADE_STEPS * FADE_STEPS)
        self.eq = nn.Linear(hidden, N_LANES * 3 * N_EQ)
        for head in (self.combo, self.length, self.shift, self.start, self.end, self.eq):
            nn.init.zeros_(head.bias)
            nn.init.normal_(head.weight, std=0.01)  # starts close to uniform
        later = torch.ones(FADE_STEPS, FADE_STEPS).triu()  # end index e means (e + 1) / 8 > start
        self.register_buffer("end_mask", later.bool())

    def fit_scaler(self, x: torch.Tensor, mask: torch.Tensor) -> None:
        rows = x[mask]
        self.mean.copy_(rows.mean(0))
        self.std.copy_(rows.std(0).clamp_min(1e-3))

    def _scaled(self, x):
        return ((x - self.mean) / self.std).clamp(-5, 5)

    def _heads(self, h):
        b = len(h)
        return (self.length(h), self.shift(h), self.start(h).view(b, N_LANES, FADE_STEPS),
                self.end(h).view(b, N_LANES, FADE_STEPS, FADE_STEPS),
                self.eq(h).view(b, N_LANES, 3, N_EQ))

    def act(self, x, mask, greedy: bool = False) -> torch.Tensor:
        """(b, 4 + 8 * 5) decisions; column 0 is the combo index, column 1 is unused."""
        def pick(logits):
            if greedy:
                return logits.argmax(-1)
            return torch.distributions.Categorical(logits=logits).sample()

        h = self.body(self._scaled(x))
        combo = pick(self.combo(h).squeeze(-1).masked_fill(~mask, -torch.inf))
        length, shift, start, end, eq = self._heads(h[torch.arange(len(h)), combo])
        s = pick(start)
        row = end.gather(2, s[..., None, None].expand(-1, -1, 1, FADE_STEPS)).squeeze(2)
        e = pick(row.masked_fill(~self.end_mask[s], -torch.inf))
        lanes = torch.cat([s[..., None], e[..., None] + 1, pick(eq)], -1)
        return torch.cat([combo[:, None], torch.zeros_like(combo)[:, None], pick(length)[:, None],
                          pick(shift)[:, None], lanes.flatten(1)], 1)

    def log_prob(self, x, mask, action) -> tuple[torch.Tensor, torch.Tensor]:
        """(log-probability, entropy estimate) of actions in ``act``'s format."""
        def score(logits, taken):
            logp = logits.log_softmax(-1)
            p = logp.exp()
            entropy = -(p * logp.masked_fill(p == 0, 0.0)).sum(-1)
            return logp.gather(-1, taken[..., None]).squeeze(-1), entropy

        h = self.body(self._scaled(x))
        combo = action[:, 0]
        parts = [score(self.combo(h).squeeze(-1).masked_fill(~mask, -torch.inf), combo)]
        length, shift, start, end, eq = self._heads(h[torch.arange(len(h)), combo])
        lanes = action[:, 4:].view(len(h), N_LANES, 5)
        s, e = lanes[..., 0], lanes[..., 1] - 1
        row = end.gather(2, s[..., None, None].expand(-1, -1, 1, FADE_STEPS)).squeeze(2)
        parts += [score(length, action[:, 2]), score(shift, action[:, 3]), score(start, s),
                  score(row.masked_fill(~self.end_mask[s], -torch.inf), e),
                  score(eq, lanes[..., 2:])]
        logp = sum(p.flatten(1).sum(1) if p.dim() > 1 else p for p, _ in parts)
        entropy = sum(h_.flatten(1).sum(1) if h_.dim() > 1 else h_ for _, h_ in parts)
        return logp, entropy


def to_recipes(action: torch.Tensor, combos) -> list:
    """Policy decisions -> action vectors of ``actions.decode`` (real exit / entry indices)."""
    out = action.cpu().numpy().astype("int8")
    for row, candidates in zip(out, combos):
        row[0], row[1] = candidates[int(row[0])]
    return list(out)


def from_recipes(actions, combos) -> torch.Tensor:
    """The inverse: logged recipes of one pair per row -> policy decisions."""
    out = torch.as_tensor(actions.astype("int64")).clone()
    for row, candidates in zip(out, combos):
        row[0] = [tuple(c) for c in candidates].index((int(row[0]), int(row[1])))
        row[1] = 0
    return out
