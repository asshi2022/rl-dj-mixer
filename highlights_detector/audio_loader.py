import numpy as np
import librosa


def load_audio(path: str) -> tuple[np.ndarray, int]:
    """Load an audio file at its native sample rate."""

    audio, sr = librosa.load(path, sr=None)
    return audio, sr
