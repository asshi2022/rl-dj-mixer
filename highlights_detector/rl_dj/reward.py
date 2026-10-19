from __future__ import annotations

import librosa
import numpy as np

WEIGHTS = {
    "beat": 2.0,
    "harmonic": 2.5,
    "energy": 1.5,
    "spectral": 1.0,
    "loudness": 1.0,
    "highlight": 2.0,
    "vocal": 3.0,
    "bass": 3.0,
}


def _rms_env(y, sr, frame=2048, hop=512):
    return librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]


def _beat_score(mix, sr):
    o = librosa.onset.onset_strength(y=mix, sr=sr)
    if len(o) < 4:
        return 1.0
    h = len(o) // 2

    def tempo(x):
        t = librosa.feature.tempo(onset_envelope=x, sr=sr)
        return float(t[0]) if len(t) else 0.0

    ta, tb = tempo(o[:h]), tempo(o[h:])
    return 1.0 / (1.0 + abs(ta - tb) / max(ta, tb, 1e-9))


def _harmonic_score(mix, sr):
    ch = librosa.feature.chroma_stft(y=mix, sr=sr)
    if ch.shape[1] < 2:
        return 1.0
    h = ch.shape[1] // 2
    a, b = ch[:, :h].mean(1), ch[:, h:].mean(1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _energy_score(mix, sr):
    env = _rms_env(mix, sr)
    if len(env) < 2:
        return 1.0
    g = np.diff(env)
    tail = int(0.75 * len(g))
    penal = np.abs(g).copy()
    rises = g[tail:] > 0
    penal[tail:][rises] = 0.0  # allow intentional build/drop near the landing
    return 1.0 / (1.0 + float(np.mean(penal)) * 20.0)


def _spectral_score(mix, sr):
    c = librosa.feature.spectral_centroid(y=mix, sr=sr)[0] / (sr / 2)
    if len(c) < 2:
        return 1.0
    return 1.0 / (1.0 + float(np.mean(np.abs(np.diff(c)))) * 20.0)


def _loudness_score(mix, sr):
    try:
        import pyloudnorm as pyln

        meter = pyln.Meter(sr)
        win, hop = int(sr * 0.4), int(sr * 0.1)
        vals = []
        for i in range(0, max(1, len(mix) - win), hop):
            seg = mix[i:i + win]
            if len(seg) < win:
                break
            lv = meter.integrated_loudness(seg)
            if np.isfinite(lv):
                vals.append(lv)
        if len(vals) < 2:
            return 1.0
        return 1.0 / (1.0 + float(np.mean(np.abs(np.diff(vals)))) / 5.0)
    except ImportError:
        env = _rms_env(mix, sr)
        db = 20.0 * np.log10(env + 1e-9)
        if len(db) < 2:
            return 1.0
        return 1.0 / (1.0 + float(np.mean(np.abs(np.diff(db)))) / 5.0)


def _overlap(a, b, sr):
    ea, eb = _rms_env(a, sr), _rms_env(b, sr)
    n = min(len(ea), len(eb))
    if n == 0:
        return 0.0
    return float(np.mean(np.minimum(ea[:n], eb[:n])))


def evaluate(result, recipe, entry_highlight_score) -> dict:
    sr, mix = result.sr, result.mix
    m = {
        "beat_score": _beat_score(mix, sr),
        "harmonic_score": _harmonic_score(mix, sr),
        "energy_score": _energy_score(mix, sr),
        "spectral_score": _spectral_score(mix, sr),
        "loudness_score": _loudness_score(mix, sr),
        "vocal_overlap_penalty": _overlap(result.a_lanes["vocals"], result.b_lanes["vocals"], sr),
        "bass_overlap_penalty": _overlap(result.a_lanes["bass"], result.b_lanes["bass"], sr),
        "highlight_bonus": float(entry_highlight_score),
    }
    m["final_reward"] = (
        WEIGHTS["beat"] * m["beat_score"]
        + WEIGHTS["harmonic"] * m["harmonic_score"]
        + WEIGHTS["energy"] * m["energy_score"]
        + WEIGHTS["spectral"] * m["spectral_score"]
        + WEIGHTS["loudness"] * m["loudness_score"]
        + WEIGHTS["highlight"] * m["highlight_bonus"]
        - WEIGHTS["vocal"] * m["vocal_overlap_penalty"]
        - WEIGHTS["bass"] * m["bass_overlap_penalty"]
    )
    return m