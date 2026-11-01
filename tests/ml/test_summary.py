from highlights_detector.ml.summary import methods_by_variant


def test_agent_seeds_are_averaged_and_foreign_context_kept_apart():
    def m(v):
        return {"reward": v, "reward_95": [v - 1, v + 1], "gap_closed": v / 10, "beats_dj_rules": .5}

    out = methods_by_variant({"DJ rules": m(7.0), "agent awr+ppo_0": m(8.0),
                              "agent awr+ppo_1": m(9.0), "agent awr+ppo_0, foreign context": m(6.0)})
    assert out["agent awr+ppo"]["reward"] == 8.5 and out["agent awr+ppo"]["seeds"] == [8.0, 9.0]
    assert out["agent awr+ppo, foreign context"]["reward"] == 6.0
    assert out["DJ rules"]["seeds"] is None and len(out) == 3
