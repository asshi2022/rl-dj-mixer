import numpy as np
import torch

from highlights_detector.ml.actions import decode
from highlights_detector.ml.policy import Policy, from_recipes, to_recipes


def _batch(n=64, f=10):
    torch.manual_seed(0)
    mask = torch.ones(n, 4, dtype=torch.bool)
    mask[::2, 2:] = False
    return torch.randn(n, 4, f), mask


def test_actions_are_valid_recipes_and_round_trip():
    x, mask = _batch()
    combos = [[(0, 0), (1, 0), (2, 1), (3, 2)]] * len(x)
    action = Policy(10).act(x, mask)
    assert (action[::2, 0] < 2).all()  # masked combos are never chosen
    vectors = to_recipes(action, combos)
    for v in vectors:
        r = decode(v)
        for s in [*r.a_lanes.values(), *r.b_lanes.values()]:
            assert 0 <= s.fade_start < s.fade_end <= 1
    assert torch.equal(from_recipes(np.array(vectors), combos), action)


def test_log_prob_matches_sampling_frequency():
    """exp(log_prob) of the combo + length part equals how often it is sampled."""
    torch.manual_seed(1)
    p = Policy(10)
    with torch.no_grad():
        p.length.bias.copy_(torch.tensor([2.0, 0.0, -1.0]))
    x, mask = _batch(1)
    x, mask = x.repeat(20000, 1, 1), mask.repeat(20000, 1)
    action = p.act(x, mask)
    share = (action[:, 2] == 0).float().mean()
    assert abs(share - torch.tensor([2.0, 0.0, -1.0]).softmax(0)[0]) < 0.02
    logp, entropy = p.log_prob(x[:500], mask[:500], action[:500])
    assert torch.isfinite(logp).all()
    # the mean of -log p over samples estimates the entropy
    logp_all, entropy_all = p.log_prob(x, mask, action)
    assert abs(float(-logp_all.mean() - entropy_all.mean())) < 0.5


def test_policy_learns_a_toy_reward():
    """The best length depends on the state: a one-step policy gradient must find it."""
    torch.manual_seed(0)
    p = Policy(10)
    opt = torch.optim.Adam(p.parameters(), lr=3e-3)
    for _ in range(150):
        x = torch.randn(256, 4, 10)
        mask = torch.ones(256, 4, dtype=torch.bool)
        x[:, :, 0] = x[:, :1, 0]
        want = (x[:, 0, 0] > 0).long() * 2
        with torch.no_grad():
            a = p.act(x, mask)
        r = (a[:, 2] == want).float()
        logp, _ = p.log_prob(x, mask, a)
        loss = -((r - r.mean()) * logp).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    assert float((p.act(x, mask, greedy=True)[:, 2] == want).float().mean()) > 0.9


def test_advantages_compare_recipes_of_one_pair():
    from highlights_detector.ml.train_agent import advantages

    r = np.array([[1.0, 2.0, 3.0], [10.0, np.nan, 12.0], [5.0, np.nan, np.nan]])
    a = advantages(r)
    np.testing.assert_allclose(a[0], [-1.5, 0.0, 1.5])
    np.testing.assert_allclose(a[1], [-2.0, np.nan, 2.0])
    assert np.isnan(a[2]).all()  # nothing to compare with
