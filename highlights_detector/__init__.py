"""Public classes are imported on first use: importing a submodule must not load torch."""
from importlib import import_module

_HOME = {
    "SongAnalyzer": "analyzer",
    "AnalysisConfig": "config",
    "HighlightExporter": "exporter",
    "FeatureExtractor": "feature_extractor",
    "Candidate": "models",
    "SegmentFeatures": "models",
    "HighlightScorer": "scorer",
    "DemucsSeparator": "separator",
    "WaveformBuilder": "waveform",
}
__all__ = [*_HOME, "build_analyzer"]


def __getattr__(name: str):
    if name in _HOME:
        return getattr(import_module(f".{_HOME[name]}", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def build_analyzer(config=None):
    """Assemble a fully wired ``SongAnalyzer`` with default components."""
    from . import (AnalysisConfig, DemucsSeparator, FeatureExtractor, HighlightExporter,
                   HighlightScorer, SongAnalyzer)

    config = config or AnalysisConfig()

    return SongAnalyzer(
        separator=DemucsSeparator(),
        feature_extractor=FeatureExtractor(config),
        scorer=HighlightScorer(),
        exporter=HighlightExporter(config.pre_seconds, config.post_seconds),
        config=config,
    )
