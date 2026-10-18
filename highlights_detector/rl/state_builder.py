def build_states(candidates):

    states = []

    for c in candidates:

        states.append({
            "vocal_entrance": c.vocal_entrance,
            "drum_entrance": c.drum_entrance,
            "beat_strength": c.beat_strength,
            "rms": c.rms,
            "energy_growth": c.energy_growth,
            "silence_break": c.silence_break,
            "vocal_gap": c.vocal_gap,
            "rms_diff": c.rms_diff
        })

    return states