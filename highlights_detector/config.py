from dataclasses import dataclass


@dataclass(frozen=True)
class AnalysisConfig:
    """Central place for every tunable constant used during analysis."""

    # Feature extraction (librosa framing).
    frame_length: int = 2048
    hop_length: int = 512

    # Silero VAD expects 16 kHz mono audio.
    vad_sample_rate: int = 16000

    # Window sizes in frames for "before/after" comparisons.
    short_window: int = 30
    long_window: int = 60

    # Candidates before this frame are ignored (need history to compare against).
    min_start_frame: int = 30

    # Smoothing kernel width for the RMS curve.
    smoothing_window: int = 5

    # A silent gap of this many seconds before a vocal counts as a full gap score.
    gap_seconds_for_full_score: float = 8.0

    # Export window around the highlight moment.
    pre_seconds: float = 1.5
    post_seconds: float = 12.0

    # How many top highlights to keep and export.
    top_n: int = 5
