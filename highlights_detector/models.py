from dataclasses import dataclass


@dataclass
class SegmentFeatures:
    """Raw, measured features for a single vocal-onset moment."""

    time: float

    energy_growth: float
    beat_strength: float
    drum_entrance: float

    vocal_gap: float
    vocal_entrance: float
    vocal_peak: float

    silence_break: float

    rms_level: float
    rms_diff: float

    time_penalty: float


@dataclass
class Candidate:
    """A scored highlight candidate, ready to rank and export."""

    features: SegmentFeatures
    score: float
    bonus: float
    file: str | None = None

    @property
    def time(self) -> float:
        return self.features.time
