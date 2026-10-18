from itertools import product


def build_transition_candidates(
    candidates_a,
    candidates_b
):
    transitions = []

    for a, b in product(
        candidates_a,
        candidates_b
    ):

        transitions.append({
            "exit_time": a.time,
            "entry_time": b.time,

            "exit_score": a.score,
            "entry_score": b.score,

            "exit_energy": a.rms,
            "entry_energy": b.rms,

            "exit_beat": a.beat_strength,
            "entry_beat": b.beat_strength,
        })

    return transitions