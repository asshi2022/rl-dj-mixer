import librosa
import numpy as np

def extract_features(y, sr):

    rms = librosa.feature.rms(y=y)[0]
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    onset = librosa.onset.onset_strength(y=y, sr=sr)

    return {
        "rms": np.mean(rms),
        "rms_curve": rms,
        "chroma": np.mean(chroma, axis=1),
        "onset": np.mean(onset),
        "spectral_centroid": np.mean(
            librosa.feature.spectral_centroid(y=y, sr=sr)
        )
    }