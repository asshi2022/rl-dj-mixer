import numpy as np
import pytest

from highlights_detector.ml import actions, dataset
from highlights_detector.ml.store import Region
from highlights_detector.rl_dj.recipe import Recipe


def test_region_reads_like_the_full_lane_and_refuses_the_rest():
    full = np.linspace(-1, 1, 100, dtype=np.float32)
    r = Region(np.round(full[40:] * 32767).astype(np.int16), 1.0, 40, 100)
    np.testing.assert_allclose(r[50:60], full[50:60], atol=1e-4)
    np.testing.assert_allclose(r[90:150], full[90:], atol=1e-4)  # past the end: shorter
    assert len(r[100:120]) == 0 and len(r) == 100
    with pytest.raises(IndexError):
        r[39:50]


def test_recipe_vector_round_trip():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = Recipe.random(rng, 8, 3)
        v = actions.encode(r)
        assert v.shape == (actions.ACTION_SIZE,) == (44,)
        assert actions.decode(v) == r


def _rows():
    rows = []
    for i in range(300):
        artist = "Big Band" if i < 40 else f"artist {i % 90}"
        genre = ("Electronic", "Pop")[i % 3 == 0]
        rows.append(dict(track_id=str(i), artist=artist, title=f"t{i}", genre_top=genre))
    rows.append(dict(track_id="dup", artist="BIG band", title="T5!", genre_top="Pop"))
    return rows


def test_selection_keeps_artists_in_one_split():
    chosen = dataset.select(_rows(), 120)
    assert chosen == dataset.select(_rows(), 120)  # reproducible
    by_artist = {}
    for r in chosen:
        by_artist.setdefault(r["artist_key"], []).append(r["split"])
    assert all(len(set(s)) == 1 and len(s) <= dataset.MAX_PER_ARTIST for s in by_artist.values())
    share = {s: sum(r["split"] == s for r in chosen) / len(chosen) for s in ("train", "val", "test")}
    assert share["train"] == pytest.approx(0.7, abs=0.05)
    assert share["test"] == pytest.approx(0.15, abs=0.05)


def test_steady_share():
    beats = np.arange(64) * 0.5
    assert dataset.steady_share(beats) == 1.0
    assert dataset.steady_share(np.delete(beats, [10, 30])) == 1.0  # missed beats are fine
    wobbly = np.cumsum(np.random.default_rng(0).uniform(0.3, 0.8, 64))
    assert dataset.steady_share(wobbly) < dataset.MIN_STEADY
