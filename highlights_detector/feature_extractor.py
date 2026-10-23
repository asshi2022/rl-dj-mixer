from dataclasses import dataclass

import numpy as np
import librosa
import torchaudio
from silero_vad import load_silero_vad, get_speech_timestamps

from .audio_loader import load_audio
from .config import AnalysisConfig
from .models import SegmentFeatures
from .utils import normalize


def extract_rms(audio: np.ndarray, config: AnalysisConfig) -> np.ndarray:
    rms = librosa.feature.rms(
        y=audio,
        frame_length=config.frame_length,
        hop_length=config.hop_length,
    )[0]
    return normalize(rms)


def extract_onset(audio: np.ndarray, sr: int) -> np.ndarray:
    onset = librosa.onset.onset_strength(y=audio, sr=sr)
    return normalize(onset)


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def _mean_before(values: np.ndarray, idx: int, width: int) -> float:
    return float(np.mean(values[max(0, idx - width):idx]))


def _mean_after(values: np.ndarray, idx: int, width: int) -> float:
    return float(np.mean(values[idx:min(len(values), idx + width)]))


@dataclass(frozen=True)
class _Signals:
    """Pre-computed signals shared across every segment of one song."""

    rms: np.ndarray
    rms_smooth: np.ndarray
    rms_diff: np.ndarray
    onset: np.ndarray
    vocals_rms: np.ndarray
    song_sr: int
    vocals_sr: int
    duration: float


class FeatureExtractor:
    """Turns a song and its stems into per-moment ``SegmentFeatures``."""

    def __init__(self, config: AnalysisConfig) -> None:
        self._config = config
        self._vad_model = load_silero_vad()

    def extract(
        self,
        song_file: str,
        vocals_file: str,
        drums_file: str,
    ) -> list[SegmentFeatures]:
        segments = self._detect_speech(vocals_file)
        if not segments:
            return []  # instrumental track: no vocal-based candidates

        signals = self._build_signals(song_file, vocals_file, drums_file)

        features: list[SegmentFeatures] = []
        prev_end = None

        for segment in segments:
            time = segment["start"] / self._config.vad_sample_rate
            gap_reference = prev_end if prev_end is not None else time

            segment_features = self._build_features(signals, time, gap_reference)
            if segment_features is not None:
                features.append(segment_features)

            prev_end = segment["end"] / self._config.vad_sample_rate

        return features

    def _build_signals(
        self,
        song_file: str,
        vocals_file: str,
        drums_file: str,
    ) -> _Signals:
        vocals_audio, vocals_sr = load_audio(vocals_file)
        drums_audio, drums_sr = load_audio(drums_file)
        song_audio, song_sr = load_audio(song_file)

        rms = extract_rms(song_audio, self._config)
        rms_smooth = _smooth(rms, self._config.smoothing_window)

        return _Signals(
            rms=rms,
            rms_smooth=rms_smooth,
            rms_diff=np.diff(rms_smooth, prepend=rms_smooth[0]),
            onset=extract_onset(drums_audio, drums_sr),
            vocals_rms=extract_rms(vocals_audio, self._config),
            song_sr=song_sr,
            vocals_sr=vocals_sr,
            duration=len(song_audio) / song_sr,
        )

    def _detect_speech(self, vocals_file: str) -> list[dict]:
        wav, sr = torchaudio.load(vocals_file)
        target_sr = self._config.vad_sample_rate

        if sr != target_sr:
            wav = torchaudio.functional.resample(wav, sr, target_sr)

        segments = get_speech_timestamps(
            wav[0],
            self._vad_model,
            sampling_rate=target_sr,
        )

        return segments

    def _build_features(
        self,
        signals: _Signals,
        time: float,
        prev_end: float,
    ) -> SegmentFeatures | None:
        config = self._config
        idx = int(time * signals.song_sr / config.hop_length)

        if idx < config.min_start_frame or idx >= len(signals.onset):
            return None

        vocals_idx = int(time * signals.vocals_sr / config.hop_length)
        if vocals_idx >= len(signals.vocals_rms):
            return None

        short = config.short_window
        long = config.long_window

        gap = max(0.0, time - prev_end)
        vocal_gap = min(gap / config.gap_seconds_for_full_score, 1.0)

        return SegmentFeatures(
            time=time,
            energy_growth=(
                _mean_after(signals.rms, idx, short)
                - _mean_before(signals.rms, idx, short)
            ),
            beat_strength=float(signals.onset[idx]),
            drum_entrance=(
                _mean_after(signals.onset, idx, short)
                - _mean_before(signals.onset, idx, short)
            ),
            vocal_gap=vocal_gap,
            vocal_entrance=(
                _mean_after(signals.vocals_rms, vocals_idx, short)
                - _mean_before(signals.vocals_rms, vocals_idx, short)
            ),
            vocal_peak=float(signals.vocals_rms[vocals_idx]),
            silence_break=(
                _mean_after(signals.rms, idx, long)
                - _mean_before(signals.rms, idx, long)
            ),
            rms_level=float(signals.rms_smooth[idx]),
            rms_diff=float(abs(signals.rms_diff[idx])),
            time_penalty=1.0 - (time / signals.duration),
        )
