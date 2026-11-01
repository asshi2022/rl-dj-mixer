from highlights_detector.ml.listening import choose_pairs, results
from tests.rl_dj.conftest import track_factory  # noqa: F401


def test_pairs_have_close_tempos_and_never_repeat_a_song(track_factory):  # noqa: F811
    bpms = [100, 101, 102, 103, 125, 127, 160]  # nothing goes with 160 (nor with its half)
    tracks = {str(k): track_factory(name=f"t{k}", bpm=float(v)) for k, v in enumerate(bpms)}
    pairs = choose_pairs(tracks, 10)
    used = [t for p in pairs for t in p]
    assert len(pairs) == 3 and len(set(used)) == 6 and "6" not in used


def test_votes_are_counted_for_the_agent():
    def vote(pair, first, second, winner, who="x"):
        return {"pair": pair, "first": first, "second": second, "winner": winner, "listener": who}

    pairs = [{"id": "1", "reward": {"agent": 9.0, "crossfade": 7.0, "search": 9.5}}]
    out = results([vote("1", "agent", "crossfade", "agent"),
                   vote("1", "crossfade", "agent", "crossfade", "y"),
                   vote("1", "search", "agent", ""), vote("1", "search", "agent", "search", "y")],
                  pairs)
    assert out["against"]["crossfade"]["wins"] == out["against"]["crossfade"]["losses"] == 1
    assert out["against"]["search"] == {"wins": 0, "losses": 1, "ties": 1, "p_value": 1.0}
    assert out["listeners"] == 2 and out["decided"] == 3
    assert abs(out["formula_agrees"] - 2 / 3) < 1e-9
