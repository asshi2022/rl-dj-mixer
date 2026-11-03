"""Train and test the RL agent (contextual bandit) in three ways.

awr      imitation of the reward log of random recipes: advantage-weighted regression.
awr+ppo  after it, PPO on fresh transitions: the agent proposes a few recipes per pair, the
         environment renders and scores them. Baseline of a recipe = mean reward of the pair's
         other recipes, so easy and hard pairs weigh the same.
critic   the policy learns from a critic fitted on the log and corrected by rendering the
         agent's own recipes (critic.py).
Validation picks the checkpoint; the test split is used once, at the end.

    python -m highlights_detector.ml.train_agent --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import REWARD, Env
from .pairs import Pairs, rewards, sample_pairs
from .dataset import read_csv
from .policy import Policy, from_recipes, to_recipes
from .store import ML_ROOT

AWR_EPOCHS = 60
AWR_BETA = 0.5  # temperature: reward points above the pair's mean
PER_PAIR = 4  # recipes per pair in a PPO batch
# wide limits: the ratio is a product over 44 decisions, the usual 0.2 and 0.05 froze the agent
PPO = dict(updates=100, pairs=80, epochs=6, minibatch=80, clip=0.5, lr=1e-3,
           entropy=0.003, target_kl=1.0)
VAL_EVERY = 5
VAL_PAIRS = 150


def load_log(root: Path, split: str) -> dict:
    d = np.load(root / f"pairs_{split}.npz")
    return {k: d[k] for k in d.files}


def _tensors(d: dict) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.as_tensor(d["x"]), torch.as_tensor(d["mask"])


def warm_start(policy: Policy, log_data: dict, seed: int, log=print) -> None:
    """Imitate logged recipes in proportion to exp(advantage / beta)."""
    torch.manual_seed(seed)
    x, mask = _tensors(log_data)
    policy.fit_scaler(x, mask)
    r = rewards(log_data)
    n, k = r.shape
    actions = from_recipes(log_data["actions"].reshape(n * k, -1),
                           np.repeat(log_data["combos"], k, axis=0))
    pair = torch.arange(n).repeat_interleave(k)
    flat = torch.as_tensor(r.reshape(-1))
    ok = torch.isfinite(flat)
    mean = torch.as_tensor(np.nanmean(r, axis=1))
    weight = ((flat - mean[pair]) / AWR_BETA).clamp(max=6.0).exp()
    actions, pair, weight = actions[ok], pair[ok], weight[ok]
    weight = weight / weight.mean()
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-3)
    # a tenth of the pairs decides when to stop
    held = torch.as_tensor(np.random.default_rng(seed).random(n) < 0.1)[pair]
    tr, ho = torch.where(~held)[0], torch.where(held)[0]
    best, state = np.inf, None
    for epoch in range(AWR_EPOCHS):
        for i in tr[torch.randperm(len(tr))].split(1024):
            p = pair[i]
            logp, _ = policy.log_prob(x[p], mask[p], actions[i])
            loss = -(weight[i] * logp).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            p = pair[ho]
            logp, _ = policy.log_prob(x[p], mask[p], actions[ho])
            held_loss = float(-(weight[ho] * logp).mean())
        if held_loss < best:
            best, state, since = held_loss, {k: v.clone() for k, v in
                                             policy.state_dict().items()}, 0
        else:
            since += 1
            if since >= 6:
                break
    policy.load_state_dict(state)
    log(f"agent: warm start stopped at epoch {epoch + 1}, held-out loss {best:.2f}")


def run_policy(policy: Policy, env: Env, data, idx, greedy: bool, per_pair: int = 1,
               context=None):
    """Rewards (len(idx), per_pair) of the policy's recipes, its decisions, all metrics.
    ``context``: indices of the pairs whose features the policy sees instead of the real
    ones (a check that it really uses them)."""
    x = torch.as_tensor(data["x"][idx]).repeat_interleave(per_pair, 0)
    mask = torch.as_tensor(data["mask"][idx]).repeat_interleave(per_pair, 0)
    if context is not None:
        x = torch.as_tensor(data["x"][context]).repeat_interleave(per_pair, 0)
        mask = mask & torch.as_tensor(data["mask"][context]).repeat_interleave(per_pair, 0)
    with torch.no_grad():
        action = policy.act(x, mask, greedy)
    combos = np.repeat(np.asarray(data["combos"], dtype=object)[idx], per_pair, axis=0)
    vectors = to_recipes(action, combos)
    tasks = [(*data["pairs"][k], np.array(vectors[n * per_pair:(n + 1) * per_pair]))
             for n, k in enumerate(idx)]
    metrics = np.stack(env.evaluate(tasks))
    return metrics[:, :, REWARD], x, mask, action, metrics


def advantages(r: np.ndarray) -> np.ndarray:
    """Reward minus the mean of the same pair's other recipes; NaN where unknown."""
    known = np.isfinite(r)
    total, count = np.nansum(r, axis=1, keepdims=True), known.sum(axis=1, keepdims=True)
    others = (total - np.where(known, r, 0.0)) / np.maximum(count - 1, 1)
    return np.where(known & (count > 1), r - others, np.nan)


def fresh_pairs(root: Path, n: int, seed: int) -> dict:
    """New training pairs (not only the logged ones)."""
    ids = [r["track_id"] for r in read_csv(root / "index.csv") if r["split"] == "train"]
    p = Pairs(root, sample_pairs(ids, n, np.random.default_rng(1000 + seed)))
    combos = np.empty(len(p.pairs), dtype=object)
    for k, c in enumerate(p.combos):
        combos[k] = [tuple(v) for v in c]
    return {"pairs": np.array(p.pairs), "x": p.x, "mask": p.mask, "combos": combos}


def _combos_as_objects(d: dict) -> dict:
    combos = np.empty(len(d["combos"]), dtype=object)
    for k, c in enumerate(d["combos"]):
        combos[k] = [tuple(int(v) for v in row) for row in c]
    return {**d, "combos": combos}


def ppo(policy: Policy, env: Env, train: dict, val: dict, folder: Path, seed: int,
        log=print, **overrides) -> None:
    cfg = {**PPO, **overrides}
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(policy.parameters(), lr=cfg["lr"])
    val_idx = np.arange(min(VAL_PAIRS, len(val["pairs"])))
    best = -np.inf
    curve = open(folder / "curve.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(curve)
    writer.writerow(["update", "recipes", "seconds", "train_reward", "val_reward", "entropy",
                     "kl"])
    t0, used = time.time(), 0
    order = rng.permutation(len(train["pairs"]))
    for update in range(cfg["updates"] + 1):
        env.step_aside(log)
        val_reward = float("nan")
        if update % VAL_EVERY == 0 or update == cfg["updates"]:
            r, *_ = run_policy(policy, env, val, val_idx, greedy=True)
            val_reward = float(np.nanmean(r))
            if val_reward > best:
                best = val_reward
                torch.save({"state": policy.state_dict(), "names": [str(n) for n in val["names"]],
                            "update": update, "val_reward": best}, folder / "policy.pt")
        if update == cfg["updates"]:
            writer.writerow([update, used, round(time.time() - t0), "", val_reward, "", ""])
            break
        if len(order) < cfg["pairs"]:
            order = rng.permutation(len(train["pairs"]))
        idx, order = order[:cfg["pairs"]], order[cfg["pairs"]:]
        r, x, mask, action, _ = run_policy(policy, env, train, idx, False, PER_PAIR)
        used += r.size
        adv = torch.as_tensor(advantages(r).reshape(-1), dtype=torch.float32)
        ok = torch.isfinite(adv)
        adv, x, mask, action = adv[ok], x[ok], mask[ok], action[ok]
        adv = adv / (adv.std() + 1e-6)  # its mean is 0 by construction
        mean_reward = float(np.nanmean(r))
        with torch.no_grad():
            old, _ = policy.log_prob(x, mask, action)
        kl = 0.0
        for _ in range(cfg["epochs"]):
            for i in torch.randperm(len(adv)).split(cfg["minibatch"]):
                logp, entropy = policy.log_prob(x[i], mask[i], action[i])
                ratio = (logp - old[i]).exp()
                gain = torch.min(ratio * adv[i],
                                 ratio.clamp(1 - cfg["clip"], 1 + cfg["clip"]) * adv[i]).mean()
                loss = -gain - cfg["entropy"] * entropy.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                opt.step()
            with torch.no_grad():
                logp, entropy = policy.log_prob(x, mask, action)
                kl = float((old - logp).mean())
            if kl > cfg["target_kl"]:
                break
        writer.writerow([update, used, round(time.time() - t0), mean_reward, val_reward,
                         float(entropy.mean()), kl])
        curve.flush()
        if update % VAL_EVERY == 0:
            log(f"agent seed {seed}: update {update}, {used} recipes, train "
                f"{mean_reward:.2f}, val {val_reward:.2f}, entropy "
                f"{float(entropy.mean()):.1f}, {time.time() - t0:.0f} s")
    curve.close()


def load_policy(path: Path) -> Policy:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    policy = Policy(len(saved["names"]))
    policy.load_state_dict(saved["state"])
    return policy.eval()


def train(root: Path = ML_ROOT, seeds=(0, 1, 2), log=print, **overrides) -> None:
    from . import critic

    logged, val = load_log(root, "train"), _combos_as_objects(load_log(root, "val"))
    for variant in ("critic", "awr+ppo"):
        for seed in seeds:
            folder = root / "models" / "agent" / f"{variant}_{seed}"
            if (folder / "done").exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            torch.manual_seed(seed)
            policy = Policy(logged["x"].shape[-1])
            if variant == "critic":
                policy.fit_scaler(*_tensors(logged))
                pairs = fresh_pairs(root, critic.CFG["rounds"] * critic.CFG["pairs"], seed)
                with Env(root) as env:
                    critic.train(policy, env, logged, pairs, val, folder, seed, log)
                (folder / "done").write_text("")
                continue
            warm_start(policy, logged, seed, log)
            only = root / "models" / "agent" / f"awr_{seed}"  # what imitation alone gives
            only.mkdir(exist_ok=True)
            torch.save({"state": policy.state_dict(), "update": 0, "val_reward": None,
                        "names": [str(n) for n in logged["names"]]}, only / "policy.pt")
            cfg = {**PPO, **overrides}
            pairs = fresh_pairs(root, cfg["updates"] * cfg["pairs"] // 2, seed)
            with Env(root) as env:
                ppo(policy, env, pairs, val, folder, seed, log, **overrides)
            (folder / "done").write_text("")


def test(root: Path = ML_ROOT, log=print) -> dict:
    """The final comparison on unseen artists: one recipe per pair for every method."""
    d = _combos_as_objects(load_log(root, "test"))
    idx = np.arange(len(d["pairs"]))
    r = rewards(d)
    rng = np.random.default_rng(0)
    methods = {"one random recipe": np.nanmean(r, axis=1),
               "crossfade": d["crossfade"][:, REWARD], "DJ rules": d["dj_rules"][:, REWARD],
               "best of 10 random": np.nanmax(r[:, rng.permutation(r.shape[1])[:10]], axis=1),
               "best of 30 random": np.nanmax(r, axis=1)}
    details = {"crossfade": d["crossfade"], "DJ rules": d["dj_rules"]}
    with Env(root) as env:
        for file in sorted((root / "models" / "agent").glob("*/policy.pt")):
            got, *_, metrics = run_policy(load_policy(file), env, d, idx, greedy=True)
            methods[f"agent {file.parent.name}"] = got[:, 0]
            details[f"agent {file.parent.name}"] = metrics[:, 0]
            # the same agent shown another pair's features: no drop = it ignores the songs
            foreign, *_ = run_policy(load_policy(file), env, d, idx, greedy=True,
                                     context=np.roll(idx, len(idx) // 2))
            methods[f"agent {file.parent.name}, foreign context"] = foreign[:, 0]
            log(f"test agent {file.parent.name}: {np.nanmean(got):.3f}, "
                f"foreign context {np.nanmean(foreign):.3f}")
    low, high = np.nanmean(methods["one random recipe"]), np.nanmean(methods["best of 30 random"])
    a_tracks = d["pairs"][:, 0]
    groups = [np.flatnonzero(a_tracks == t) for t in np.unique(a_tracks)]
    boot = [np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
            for _ in range(1000)]
    report = {}
    for name, v in methods.items():
        draws = [np.nanmean(v[i]) for i in boot]
        report[name] = {"reward": float(np.nanmean(v)),
                        "reward_95": [float(q) for q in np.percentile(draws, [2.5, 97.5])],
                        "gap_closed": float((np.nanmean(v) - low) / (high - low)),
                        "beats_dj_rules": float(np.nanmean(v > methods["DJ rules"]))}
    from .env import METRICS
    out = {"methods": report, "pairs": len(idx), "metrics": {
        k: dict(zip(METRICS, np.nanmean(m, axis=0).tolist())) for k, m in details.items()}}
    (root / "models" / "agent.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    np.savez(root / "models" / "agent_test.npz", **{k.replace(" ", "_"): v
                                                    for k, v in methods.items()})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    train(seeds=args.seeds)
    print(json.dumps(test()["methods"], indent=1))
