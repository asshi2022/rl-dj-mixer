from .config import AnalysisConfig
from .exporter import HighlightExporter
from .feature_extractor import FeatureExtractor
from .models import Candidate, SegmentFeatures
from .scorer import HighlightScorer
from .separator import DemucsSeparator


class SongAnalyzer:
    """Orchestrates separation, feature extraction, scoring and export."""

    def __init__(
        self,
        separator: DemucsSeparator,
        feature_extractor: FeatureExtractor,
        scorer: HighlightScorer,
        exporter: HighlightExporter,
        config: AnalysisConfig,
    ) -> None:
        self._separator = separator
        self._feature_extractor = feature_extractor
        self._scorer = scorer
        self._exporter = exporter
        self._config = config

    def analyze(self, song_file: str) -> list[Candidate]:
        vocals_file, drums_file = self._separator.separate(song_file)

        segment_features = self._feature_extractor.extract(
            song_file,
            vocals_file,
            drums_file,
        )

        candidates = [self._to_candidate(f) for f in segment_features]
        candidates = [c for c in candidates if c.score > 0]
        candidates.sort(key=lambda c: c.score, reverse=True)

        top = candidates[: self._config.top_n]
        self._exporter.export(song_file, top)

        return top

    def _to_candidate(self, features: SegmentFeatures) -> Candidate:
        score, bonus = self._scorer.score(features)
        return Candidate(features=features, score=score, bonus=bonus)
