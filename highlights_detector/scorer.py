from .models import SegmentFeatures


class HighlightScorer:
    """Combines segment features into a single ranking score."""

    def score(self, features: SegmentFeatures) -> tuple[float, float]:
        f = features

        base = (
            f.energy_growth * 0.15 +
            f.beat_strength * 0.10 +
            f.drum_entrance * 0.20 +
            f.vocal_entrance * 0.30 +
            f.vocal_peak * 0.15 +
            f.vocal_gap * 0.25 +
            f.silence_break * 0.20 +
            f.rms_level * 0.05
        )

        bonus = (
            f.vocal_gap * 0.35 +
            f.vocal_entrance * 0.9 +
            f.drum_entrance * 1.3 +
            f.vocal_peak * 0.4 +
            f.silence_break * 0.6 +
            f.energy_growth * 0.8 +
            f.beat_strength * 0.8 +
            f.vocal_entrance * f.drum_entrance * 0.8
        )

        score = (base + bonus) * (0.6 + 0.4 * f.time_penalty)

        return score, bonus
