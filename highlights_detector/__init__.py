from .analyzer import SongAnalyzer
from .config import AnalysisConfig
from .exporter import HighlightExporter
from .feature_extractor import FeatureExtractor
from .models import Candidate, SegmentFeatures
from .scorer import HighlightScorer
from .separator import DemucsSeparator
from .waveform import WaveformBuilder

__all__ = [
    "AnalysisConfig",
    "Candidate",
    "SegmentFeatures",
    "SongAnalyzer",
    "DemucsSeparator",
    "FeatureExtractor",
    "HighlightScorer",
    "HighlightExporter",
    "WaveformBuilder",
    "build_analyzer",
]


def build_analyzer(config: AnalysisConfig | None = None) -> SongAnalyzer:
    """Assemble a fully wired ``SongAnalyzer`` with default components."""

    config = config or AnalysisConfig()

    return SongAnalyzer(
        separator=DemucsSeparator(),
        feature_extractor=FeatureExtractor(config),
        scorer=HighlightScorer(),
        exporter=HighlightExporter(config.pre_seconds, config.post_seconds),
        config=config,
    )
