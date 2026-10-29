import pytest

from highlights_detector.rl_dj.optimizer import Best, pair_prescore, search
from highlights_detector.rl_dj.render import PairContext, RenderResult


@pytest.fixture
def ctx(track_factory):
    a = track_factory(name="a", bpm=120.0, n_bars=24, exits=(8, 12, 16), entries=(8,))
    b = track_factory(name="b", bpm=124.0, n_bars=24, exits=(16,), entries=(6, 8, 10))
    return PairContext.build(a, b)


def test_prescore_formula(ctx):
    s = pair_prescore(ctx, 0, 0)
    ex, en = ctx.a.exits[0], ctx.b.entries[0]
    # equal loudness, no vocals, same key: score + min(score,1) + 1 + 1 - 0
    assert s == pytest.approx(ex.score + min(en.score, 1.0) + 1.0 + 1.0)


def test_prescore_vocal_clash_and_energy(ctx):
    base = pair_prescore(ctx, 0, 0)
    i, j = ctx.a.exits[0].bar, ctx.b.entries[0].bar
    ctx.beatmatched = False  # isolate the clash term from the stretch term
    ctx.a.bar_vocal[i:i + 4] = 1.0
    ctx.b.bar_vocal[j - 4:j] = 1.0
    assert pair_prescore(ctx, 0, 0) == pytest.approx(base - 1.0)
    ctx.b.bar_loudness_db[j - 4:j] += 6.0
    assert pair_prescore(ctx, 0, 0) == pytest.approx(base - 1.0 - 0.5)


def test_prescore_penalises_stretched_vocal_exit(ctx):
    from highlights_detector.rl_dj.render import VOCAL_STRETCH_LIMIT
    i = ctx.a.exits[0].bar
    ctx.beatmatched = True
    ctx.ratio = 1.06
    base = pair_prescore(ctx, 0, 0)
    ctx.a.bar_vocal[i] = 0.5
    assert pair_prescore(ctx, 0, 0) == pytest.approx(base - 0.5)  # full weight above limit
    ctx.ratio = 1.0 + VOCAL_STRETCH_LIMIT / 2
    assert pair_prescore(ctx, 0, 0) == pytest.approx(base - 0.25)  # scaled below it
    ctx.ratio = 1.06
    ctx.beatmatched = False
    assert pair_prescore(ctx, 0, 0) == pytest.approx(base)  # no stretch, no term


def test_prescore_clips_slices(ctx):
    from dataclasses import replace
    ctx.b.entries[0] = replace(ctx.b.entries[0], bar=2)  # fewer than 4 bars before
    ctx.a.exits[0] = replace(ctx.a.exits[0], bar=ctx.a.n_bars - 1)
    assert isinstance(pair_prescore(ctx, 0, 0), float)


def test_search_returns_best_of_samples(ctx):
    best = search(ctx, n_samples=6, seed=1)
    assert isinstance(best, Best)
    assert isinstance(best.result, RenderResult)
    assert best.reward == best.metrics["final_reward"]
    assert best.top[0][0] == best.reward
    assert best.top[0][1] is best.recipe


def test_top_are_distinct_pairs(ctx):
    best = search(ctx, n_samples=10, seed=2)
    pairs = [(r.exit_choice, r.entry_choice) for _, r, _ in best.top]
    assert len(set(pairs)) == len(pairs) <= 3
    rewards = [t[0] for t in best.top]
    assert rewards == sorted(rewards, reverse=True)


def test_search_restricted_to_top_pairs(ctx, tmp_path):
    import json
    root = tmp_path / "exp"
    search(ctx, n_samples=8, top_pairs=2, seed=3, save_root=root)
    ranked = sorted(((pair_prescore(ctx, i, j), i, j)
                     for i in range(len(ctx.a.exits)) for j in range(len(ctx.b.entries))),
                    key=lambda t: (-t[0], t[1], t[2]))
    allowed = {(i, j) for _, i, j in ranked[:2]}
    folders = list(root.iterdir())
    assert len(folders) == 8
    for f in folders:
        d = json.loads((f / "recipe.json").read_text())
        assert (d["exit_choice"], d["entry_choice"]) in allowed


def test_progress_called(ctx):
    calls = []
    search(ctx, n_samples=5, seed=0, progress=lambda f, t: calls.append((f, t)))
    assert len(calls) >= 5
    fr = [c[0] for c in calls]
    assert fr == sorted(fr) and 0 <= fr[0] and fr[-1] <= 1.0


def test_rejects_zero_samples(ctx):
    with pytest.raises(ValueError):
        search(ctx, n_samples=0)


def test_deterministic_with_seed(ctx):
    x = search(ctx, n_samples=6, seed=5)
    y = search(ctx, n_samples=6, seed=5)
    assert x.recipe.to_dict() == y.recipe.to_dict()
    assert x.reward == y.reward
