import torch

from highlights_detector import feature_extractor as fe
from highlights_detector.config import AnalysisConfig


def test_extract_returns_empty_without_vocals(monkeypatch):
    monkeypatch.setattr(fe, "load_silero_vad", lambda: object())
    monkeypatch.setattr(fe, "get_speech_timestamps", lambda *a, **k: [])
    monkeypatch.setattr(fe.torchaudio, "load", lambda f: (torch.zeros(1, 16000), 16000))
    ex = fe.FeatureExtractor(AnalysisConfig())
    monkeypatch.setattr(ex, "_build_signals", lambda *a: object())
    assert ex.extract("s.mp3", "v.wav", "d.wav") == []
