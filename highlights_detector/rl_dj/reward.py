"""Transition reward v2 (spec 2.8): a dict of named components plus ``final_reward``.

``final_reward`` is the only thing the search (and later the RL policy) optimises. Binding
principle: a transition must sound natural to a listener, not mathematically flat, so a rise
in energy into the landing is forgiven (and the drop itself is rewarded by ``intent_bonus``),
while vocal / bass / harmonic clashes are soft, heavily weighted penalties.

Mix-level scores (energy / spectral / loudness) use the transition window ``mix[:window_n]``;
overlaps and the harmonic clash use the window part of the A and B lanes.
"""
from __future__ import annotations

import librosa
import numpy as np
from scipy.signal import lfilter

from .keys import camelot_distance, camelot_score, shift_camelot

# Weights of each component in ``final_reward`` (hand-tuned by ear, spec 2.8).
WEIGHTS = {
    "beat_alignment": 0.0,  # control metric: exact by construction, never optimised
    "harmonic_clash_penalty": 3.0,
    "camelot_score": 2.0,
    "energy_score": 1.5,
    "spectral_score": 1.0,
    "loudness_score": 1.0,
    "vocal_overlap_penalty": 3.0,
    "bass_overlap_penalty": 3.0,
    "highlight_bonus": 2.0,
    "intent_bonus": 2.0,
    "exit_score": 1.5,
    "key_shift_cost": 0.3,
}
PENALTIES = frozenset({"harmonic_clash_penalty", "vocal_overlap_penalty",
                       "bass_overlap_penalty", "key_shift_cost"})

# Frame analysis (librosa STFT framing at the search rate).
FRAME = 2048
HOP = 512
EPS = 1e-9

# Energy: mean |d RMS| per frame is scaled before 1 / (1 + x); rises in the last
# LANDING_ZONE of the window (a build into the drop) are forgiven.
ENERGY_SCALE = 20.0
LANDING_ZONE = 0.25
# Spectral: mean |d centroid| (as a fraction of Nyquist) per frame, scaled.
SPECTRAL_SCALE = 20.0
# Loudness: 400 ms blocks, 100 ms hop (BS.1770 momentary); mean |d LUFS| / LOUDNESS_DB_SCALE.
LOUD_BLOCK_S = 0.4
LOUD_HOP_S = 0.1
LOUDNESS_DB_SCALE = 5.0
LUFS_OFFSET = -0.691
LUFS_ABS_GATE = -70.0  # blocks below this are silence and skipped (BS.1770 absolute gate)

# Harmonic clash: chroma of the pitched lanes of each side.
HARMONIC_LANES = ("bass", "other", "vocals")

# Intent bonus: post-roll loudness vs the last INTENT_BARS of the window, INTENT_DB_FULL
# dB louder -> full bonus.
INTENT_BARS = 2
INTENT_DB_FULL = 6.0

# Beat alignment: A's onset envelope around each of B's downbeats in the window. Proximity =
# strongest A onset within +-BEAT_TOL_S / strongest A onset within +- half a beat: 1 when A
# hits on B's downbeat, ~0 when A's hit is off the downbeat. Downbeats with no real A hit
# (weaker than HIT_FRAC of A's median onset peak) within half a beat are not measured.
BEAT_TOL_S = 0.05  # the search-rate stretch smears drum hits by ~30 ms
ONSET_HOP = 256
BEATS_PER_BAR = 4
ONSET_PEAK_FRAC = 0.1  # onset-envelope local maxima above this fraction of the max are hits
HIT_FRAC = 0.5  # a real hit is at least half of A's median onset peak
EDGE_N = FRAME  # downbeats closer than this to the window start are not measured


# --------------------------------------------------------------------------- helpers


def _mono(y) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    return y.mean(axis=1) if y.ndim == 2 else y


def _rms_env(y, frame=FRAME, hop=HOP):
    return librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]


def loud_db(x) -> float:
    """20 log10(RMS + eps) of a segment (a plain level, for relative comparisons)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float(20.0 * np.log10(EPS))
    return float(20.0 * np.log10(np.sqrt(np.mean(x * x)) + EPS))


def _k_weight(y, sr):
    """BS.1770 K-weighting via pyloudnorm's filter design; plain signal if unavailable."""
    try:
        from pyloudnorm.iirfilter import IIRfilter
    except ImportError:
        return y
    out = np.asarray(y, dtype=np.float64)
    for f in (IIRfilter(4.0, 1 / np.sqrt(2), 1500.0, sr, "high_shelf"),
              IIRfilter(0.0, 0.5, 38.0, sr, "high_pass")):
        out = lfilter(f.b, f.a, out)
    return out


# --------------------------------------------------------------------------- mix-level scores


def _energy_score(mix, sr):
    env = _rms_env(mix)
    if len(env) < 2:
        return 1.0
    g = np.diff(env)
    tail = int((1.0 - LANDING_ZONE) * len(g))
    penal = np.abs(g)
    penal[tail:][g[tail:] > 0] = 0.0  # a build into the drop sounds natural: not penalised
    return float(1.0 / (1.0 + float(np.mean(penal)) * ENERGY_SCALE))


def _spectral_score(mix, sr):
    c = librosa.feature.spectral_centroid(y=mix, sr=sr, n_fft=FRAME, hop_length=HOP)[0]
    c = c / (sr / 2)
    if len(c) < 2:
        return 1.0
    return float(1.0 / (1.0 + float(np.mean(np.abs(np.diff(c)))) * SPECTRAL_SCALE))


def _loudness_score(mix, sr):
    """Steadiness of momentary loudness: one vectorised pass of 400 ms block powers."""
    y = _k_weight(np.asarray(mix, dtype=np.float64), sr)
    win, hop = int(sr * LOUD_BLOCK_S), int(sr * LOUD_HOP_S)
    if len(y) < win + hop:
        return 1.0
    cs = np.concatenate([[0.0], np.cumsum(y * y)])
    starts = np.arange(0, len(y) - win + 1, hop)
    power = np.maximum((cs[starts + win] - cs[starts]) / win, 0.0)
    lufs = LUFS_OFFSET + 10.0 * np.log10(power + EPS * EPS)
    lufs = lufs[lufs > LUFS_ABS_GATE]
    if len(lufs) < 2:
        return 1.0
    return float(1.0 / (1.0 + float(np.mean(np.abs(np.diff(lufs)))) / LOUDNESS_DB_SCALE))


# --------------------------------------------------------------------------- overlap scores


def _overlap(a, b, ref_rms):
    """Mean simultaneous level of two lanes, relative to the window mix's peak frame RMS.

    Relative, so the penalty does not depend on mastering level; against the mix (not the
    pair itself), so faint stem bleed overlapping faint bleed stays small.
    """
    if ref_rms < EPS:
        return 0.0
    ea, eb = _rms_env(a), _rms_env(b)
    n = min(len(ea), len(eb))
    if n == 0:
        return 0.0
    return float(np.mean(np.minimum(ea[:n], eb[:n])) / ref_rms)


def _harmonic_clash(a, b, sr):
    """Mean over frames of (1 - cos(chroma_A, chroma_B)) * min(rms_A, rms_B) / max_rms."""
    ra, rb = _rms_env(a), _rms_env(b)
    max_rms = float(max(ra.max(initial=0.0), rb.max(initial=0.0)))
    if max_rms < EPS:
        return 0.0
    weight = np.minimum(ra, rb) / max_rms
    if float(weight.max(initial=0.0)) < EPS:
        return 0.0
    ca = librosa.feature.chroma_stft(y=a, sr=sr, n_fft=FRAME, hop_length=HOP)
    cb = librosa.feature.chroma_stft(y=b, sr=sr, n_fft=FRAME, hop_length=HOP)
    n = min(ca.shape[1], cb.shape[1], len(weight))
    ca, cb, weight = ca[:, :n], cb[:, :n], weight[:n]
    norms = np.linalg.norm(ca, axis=0) * np.linalg.norm(cb, axis=0)
    cos = np.sum(ca * cb, axis=0) / (norms + EPS)
    return float(np.mean((1.0 - np.clip(cos, 0.0, 1.0)) * weight))


# --------------------------------------------------------------------------- control / intent


def _beat_alignment(a_sum, sr, downbeats_n, bar_n):
    """Mean over B's downbeats of how close A's strongest nearby onset is to the downbeat."""
    if len(downbeats_n) == 0 or len(a_sum) < FRAME:
        return 0.0
    env = librosa.onset.onset_strength(y=a_sum, sr=sr, hop_length=ONSET_HOP)
    top = float(env.max(initial=0.0))
    if top < EPS:
        return 0.0  # A has no onsets at all: not measurable
    # A's typical hit strength: median height of its onset peaks
    inner = env[1:-1]
    peaks = inner[(inner >= env[:-2]) & (inner > env[2:]) & (inner >= ONSET_PEAK_FRAC * top)]
    hit = HIT_FRAC * (float(np.median(peaks)) if peaks.size else top)
    tol = max(1, int(round(BEAT_TOL_S * sr / ONSET_HOP)))
    half_beat = max(tol + 1, int(round(bar_n / BEATS_PER_BAR / 2 / ONSET_HOP)))
    vals = []
    for p in downbeats_n:
        if p < EDGE_N:
            continue  # the envelope has no frame before the window: an onset here is invisible
        f = int(round(p / ONSET_HOP))
        wide = float(env[max(0, f - half_beat):f + half_beat + 1].max(initial=0.0))
        if wide < hit:
            continue  # no A hit within half a beat (faded out / no drums): not measurable
        vals.append(float(env[max(0, f - tol):f + tol + 1].max(initial=0.0)) / wide)
    return float(np.mean(vals)) if vals else 0.0


def _window_downbeats(result, b) -> np.ndarray:
    """Sample positions in the window of B's downbeats (B's lead-in starts at b_start_s)."""
    pos = np.round((np.asarray(b.downbeats, dtype=float) - result.b_start_s) * result.sr)
    return pos[(pos >= 0) & (pos < result.window_n)].astype(int)


def _intent_bonus(mix, window_n, post_n, bar_n):
    if post_n <= 0 or window_n <= 0:
        return 0.0
    n2 = int(round(INTENT_BARS * bar_n))
    n2 = window_n if n2 <= 0 else min(n2, window_n)
    rise = loud_db(mix[window_n:window_n + post_n]) - loud_db(mix[window_n - n2:window_n])
    return float(np.clip(rise / INTENT_DB_FULL, 0.0, 1.0))


# --------------------------------------------------------------------------- evaluate


def evaluate(result, recipe, ctx) -> dict:
    sr, w = result.sr, result.window_n
    mix = _mono(result.mix)
    window = mix[:w]
    a_lanes = {k: _mono(v)[:w] for k, v in result.a_lanes.items()}
    b_lanes = {k: _mono(v)[:w] for k, v in result.b_lanes.items()}
    a_harm = sum(a_lanes[k] for k in HARMONIC_LANES)
    b_harm = sum(b_lanes[k] for k in HARMONIC_LANES)
    mix_rms = float(_rms_env(window).max(initial=0.0))  # loudest frame of the window
    a, b = ctx.a, ctx.b

    m = {
        "beat_alignment": _beat_alignment(sum(a_lanes.values()), sr,
                                          _window_downbeats(result, b), result.bar_n),
        "harmonic_clash_penalty": _harmonic_clash(a_harm, b_harm, sr),
        "camelot_score": float(camelot_score(camelot_distance(
            a.camelot, shift_camelot(b.camelot, recipe.key_shift)))),
        "energy_score": _energy_score(window, sr),
        "spectral_score": _spectral_score(window, sr),
        "loudness_score": _loudness_score(window, sr),
        "vocal_overlap_penalty": _overlap(a_lanes["vocals"], b_lanes["vocals"], mix_rms),
        "bass_overlap_penalty": _overlap(a_lanes["bass"], b_lanes["bass"], mix_rms),
        "highlight_bonus": float(min(b.entries[recipe.entry_choice].score, 1.0)),
        "intent_bonus": _intent_bonus(mix, w, result.post_n, result.bar_n),
        "exit_score": float(a.exits[recipe.exit_choice].score),
        "key_shift_cost": float(abs(recipe.key_shift)),
    }
    m["final_reward"] = float(sum((-1.0 if k in PENALTIES else 1.0) * wt * m[k]
                                  for k, wt in WEIGHTS.items()))
    return m
