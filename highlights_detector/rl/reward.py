import numpy as np

def compute_reward(prev_state, next_state):
    smoothness = 1.0 - abs(next_state["rms"] - prev_state["rms"])

    vocal_hit = next_state["vocal_entrance"]
    drum_hit = next_state["drum_entrance"]
    energy = next_state["energy_growth"]

    jerk_penalty = abs(next_state["rms_diff"])

    return (
        2.0 * vocal_hit +
        1.5 * drum_hit +
        1.2 * energy +
        smoothness -
        1.5 * jerk_penalty
    )