import librosa


def extract_track_features(path):

    y, sr = librosa.load(path, sr=None)

    tempo, _ = librosa.beat.beat_track(
        y=y,
        sr=sr
    )

    chroma = librosa.feature.chroma_stft(
        y=y,
        sr=sr
    ).mean(axis=1)

    rms = librosa.feature.rms(
        y=y
    ).mean()

    return {
        "tempo": float(tempo),
        "energy": float(rms),
        "chroma": chroma.tolist()
    }