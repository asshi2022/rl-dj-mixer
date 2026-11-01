"""Transition reward v2 (spec 2.8): a dict of named components plus ``final_reward``.

``final_reward`` is the only thing the search (and later the RL policy) optimises. Binding
principle: a transition must sound natural to a listener, not mathematically flat, so a rise
in energy into the landing is forgiven and a moderate drop is rewarded (``intent_bonus``),
while vocal / bass / harmonic clashes and dead air are heavily weighted penalties.

Energy and loudness are measured on the window plus half a bar past the landing (so the
landing jump is seen); spectral and the dip penalty on the window ``mix[:window_n]``;
overlaps, the harmonic clash and beat alignment on the window part of the A and B lanes.
A silent window scores 0 on the mix-level smoothness terms: nothing is not "smooth".
"""
from __future__ import annotations

import librosa
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import lfilter

from . import fast_librosa
from .keys import camelot_distance, camelot_score, shift_camelot

fast_librosa.install()

# Weights of each component in ``final_reward`` (hand-tuned by ear, spec 2.8).
WEIGHTS = {
    # control metric, reported but not optimised: low values on a beat-matched pair point
    # at a beat-grid / stretch problem
    "beat_alignment": 0.0,
    "harmonic_clash_penalty": 3.0,
    "camelot_score": 2.0,
    "energy_score": 1.5,
    "spectral_score": 1.0,
    "loudness_score": 1.0,
    "dip_penalty": 2.0,
    "vocal_overlap_penalty": 3.0,
    "bass_overlap_penalty": 3.0,
    "highlight_bonus": 2.0,
    "intent_bonus": 2.0,
    "exit_score": 1.5,
    "key_shift_cost": 0.3,
}
PENALTIES = frozenset({"harmonic_clash_penalty", "dip_penalty", "vocal_overlap_penalty",
                       "bass_overlap_penalty", "key_shift_cost"})

# Frame analysis (librosa STFT framing at the search rate).
FRAME = 2048
HOP = 512
EPS = 1e-9
BEATS_PER_BAR = 4
DEFAULT_BAR_S = 2.0  # used when a result carries no bar length (120 BPM)
SILENCE_RMS = 1e-4  # window whose loudest frame is below -80 dBFS: silent

# Energy: RMS envelope smoothed over ENERGY_SMOOTH_S, in dB (floored ENERGY_FLOOR_DB under
# its peak, so the score does not depend on level); score = 1 / (1 + mean |d dB|/s / scale).
# Rises in the last LANDING_ZONE of the segment (a build into the drop) are forgiven.
ENERGY_SMOOTH_S = 0.5
ENERGY_FLOOR_DB = 60.0
ENERGY_DB_PER_S = 20.0  # real music moves ~7 dB/s at this smoothing -> ~0.75
LANDING_ZONE = 0.25
LANDING_LOOKAHEAD_BARS = 0.5  # energy / loudness also see this much past the landing
# Spectral: mean |d centroid| (as a fraction of Nyquist) per frame, scaled.
SPECTRAL_SCALE = 20.0
# Loudness: 400 ms blocks, 100 ms hop (BS.1770 momentary); mean |d LUFS| / LOUDNESS_DB_SCALE.
LOUD_BLOCK_S = 0.4
LOUD_HOP_S = 0.1
LOUDNESS_DB_SCALE = 5.0
LUFS_OFFSET = -0.691
LUFS_ABS_GATE = -70.0  # blocks below this are silence (BS.1770 absolute gate)
# Dip (dead air): 1-beat LUFS blocks of the window, silent blocks floored at LUFS_ABS_GATE;
# dip = median - min; penalty ramps from DIP_FREE_DB to DIP_FREE_DB + DIP_RAMP_DB, and is 1
# when the median beat itself is silent (median - min would read 0 there).
DIP_FREE_DB = 6.0
DIP_RAMP_DB = 12.0

# Activity of a lane in a frame (overlaps, harmonic clash): above ACTIVE_OWN_DB of its own
# window peak and above ACTIVE_MIX_DB of the mix in that frame.
ACTIVE_OWN_DB = -30.0
ACTIVE_MIX_DB = -20.0
# Overlap: penalty = 1 - exp(-clash seconds / tau), clash seconds = sum over frames where both
# lanes are active of min(a, b) / mix; tau = CLASH_TAU_BARS bars. Half a bar, not one: with
# one bar even a 1-bar clash of two vocals alone tops out at 1 - exp(-0.71) = 0.51.
CLASH_TAU_BARS = 0.5

# Harmonic clash: beat-smoothed CQT chroma of the pitched lanes of each side (mean-removed,
# L2-normalised), consonance through an interval-class kernel (index = semitones from A's
# pitch class to B's). Frames with consonance >= CONS_OK cost nothing; the clash seconds are
# turned into a penalty like the overlaps, with tau = HARMONIC_TAU_BARS bars.
HARMONIC_LANES = ("bass", "other", "vocals")
INTERVAL_CONSONANCE = np.array([
    1.0,   # unison / octave
    -0.8,  # minor 2nd
    -0.3,  # major 2nd
    0.5,   # minor 3rd
    0.5,   # major 3rd
    0.8,   # perfect 4th
    -1.0,  # tritone
    0.8,   # perfect 5th
    0.5,   # minor 6th
    0.5,   # major 6th
    -0.3,  # minor 7th
    -0.8,  # major 7th
])
CONS_OK = 0.3
HARMONIC_TAU_BARS = 1.0
CONSONANCE_KERNEL = np.array([[INTERVAL_CONSONANCE[(j - i) % 12] for j in range(12)]
                              for i in range(12)])

# Intent bonus: rise = post-roll loudness - last INTENT_BARS of the window. Full bonus from
# INTENT_FULL_DB to INTENT_TAPER_DB, then tapering to 0 at INTENT_TAPER_DB + INTENT_TAPER_SPAN
# (a slam out of near-silence is not a natural drop).
INTENT_BARS = 2
INTENT_FULL_DB = 3.0
INTENT_TAPER_DB = 12.0
INTENT_TAPER_SPAN = 12.0

# Beat alignment: A's onset envelope around each of B's downbeats in the window. Proximity =
# strongest A onset within +-BEAT_TOL_S / strongest A onset within +- half a beat: 1 when A
# hits on B's downbeat, ~0 when A's hit is off the downbeat. Downbeats with no real A hit
# (weaker than HIT_FRAC of A's median onset peak) within half a beat are not measured.
BEAT_TOL_S = 0.05  # the search-rate stretch smears drum hits by ~30 ms
ONSET_HOP = 256
ONSET_PEAK_FRAC = 0.1  # onset-envelope local maxima above this fraction of the max are hits
HIT_FRAC = 0.5  # a real hit is at least half of A's median onset peak
EDGE_N = FRAME  # downbeats closer than this to the window start are not measured
ALIGN_MIN_DOWNBEATS = 4  # fewer measurable downbeats: beat_alignment is NaN (not measurable)


# --------------------------------------------------------------------------- helpers


def _mono(y) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    return y.mean(axis=1) if y.ndim == 2 else y


def _rms_env(y, frame=FRAME, hop=HOP):
    return librosa.feature.rms(y=y, frame_length=frame, hop_length=hop)[0]


def _db(x):
    return 20.0 * np.log10(x)


def loud_db(x) -> float:
    """20 log10(RMS + eps) of a segment (a plain level, for relative comparisons)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float(_db(EPS))
    return float(_db(np.sqrt(np.mean(x * x)) + EPS))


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


def _block_lufs(y, win, hop):
    """Momentary-style loudness of blocks [i*hop, i*hop + win) of K-weighted y (no gating)."""
    cs = np.concatenate([[0.0], np.cumsum(y * y)])
    starts = np.arange(0, len(y) - win + 1, hop)
    power = np.maximum((cs[starts + win] - cs[starts]) / win, 0.0)
    return LUFS_OFFSET + 10.0 * np.log10(power + EPS * EPS)


def _silent(y) -> bool:
    return len(y) == 0 or float(_rms_env(y).max(initial=0.0)) < SILENCE_RMS


def _bar_s(result) -> float:
    return result.bar_n / result.sr if result.bar_n > 0 else DEFAULT_BAR_S


def _active(r, mix_r):
    """Frames where a lane is audible: near its own peak and not buried in the mix."""
    peak = float(r.max(initial=0.0))
    if peak < EPS:
        return np.zeros(len(r), dtype=bool)
    return (r > peak * 10 ** (ACTIVE_OWN_DB / 20)) & (r > mix_r * 10 ** (ACTIVE_MIX_DB / 20))


def _frames(*envs):
    n = min(len(e) for e in envs)
    return [e[:n] for e in envs]


# --------------------------------------------------------------------------- mix-level scores


def _energy_score(mix, sr):
    """Level-independent smoothness of the energy contour; landing-zone rises are free."""
    if _silent(mix):
        return 0.0
    env = _rms_env(mix)
    if len(env) < 2:
        return 1.0
    k = max(1, int(round(ENERGY_SMOOTH_S * sr / HOP)))
    env = np.sqrt(uniform_filter1d(env.astype(np.float64) ** 2, k, mode="nearest"))
    db = _db(np.maximum(env, EPS))
    db = np.maximum(db, db.max() - ENERGY_FLOOR_DB)
    g = np.diff(db)
    tail = int((1.0 - LANDING_ZONE) * len(g))
    penal = np.abs(g)
    penal[tail:][g[tail:] > 0] = 0.0  # a build into the drop sounds natural: not penalised
    rate = float(np.mean(penal)) * sr / HOP  # dB per second
    return float(1.0 / (1.0 + rate / ENERGY_DB_PER_S))


def _spectral_score(mix, sr):
    if _silent(mix):
        return 0.0
    c = librosa.feature.spectral_centroid(y=mix, sr=sr, n_fft=FRAME, hop_length=HOP)[0]
    c = c / (sr / 2)
    if len(c) < 2:
        return 1.0
    return float(1.0 / (1.0 + float(np.mean(np.abs(np.diff(c)))) * SPECTRAL_SCALE))


def _loudness_score(mix, sr):
    """Steadiness of momentary loudness: one vectorised pass of 400 ms block powers."""
    if _silent(mix):
        return 0.0
    y = _k_weight(np.asarray(mix, dtype=np.float64), sr)
    win, hop = int(sr * LOUD_BLOCK_S), int(sr * LOUD_HOP_S)
    if len(y) < win + hop:
        return 1.0
    lufs = _block_lufs(y, win, hop)
    lufs = lufs[lufs > LUFS_ABS_GATE]
    if len(lufs) < 2:
        return 1.0
    return float(1.0 / (1.0 + float(np.mean(np.abs(np.diff(lufs)))) / LOUDNESS_DB_SCALE))


def _dip_penalty(window, sr, beat_n):
    """Dead air: how far the quietest beat of the window falls under the median beat."""
    y = _k_weight(np.asarray(window, dtype=np.float64), sr)
    beat_n = max(1, int(round(beat_n)))
    if len(y) < 2 * beat_n:
        return 0.0
    lufs = np.maximum(_block_lufs(y, beat_n, beat_n), LUFS_ABS_GATE)  # silence counts
    median = float(np.median(lufs))
    if median <= LUFS_ABS_GATE:
        return 1.0  # at least half the window is dead air
    dip = median - float(lufs.min())
    return float(np.clip((dip - DIP_FREE_DB) / DIP_RAMP_DB, 0.0, 1.0))


# --------------------------------------------------------------------------- clash scores


def _overlap(a, b, mix_r, sr, tau_s):
    """Saturating clash penalty: 1 - exp(-sum_t min(a_t, b_t)/mix_t * hop/sr / tau).

    Frame-local and scale-free (each frame's share of the mix), counted only where both lanes
    are audible, and not diluted by a longer window.
    """
    ra, rb, mr = _frames(_rms_env(a), _rms_env(b), mix_r)
    both = _active(ra, mr) & _active(rb, mr)
    share = np.where(both, np.minimum(ra, rb) / (mr + EPS), 0.0)
    clash_s = float(np.sum(share)) * HOP / sr
    return float(1.0 - np.exp(-clash_s / tau_s))


def _smooth_chroma(y, sr, k):
    """Beat-smoothed chroma per frame, mean-removed and L2-normalised (pitch-class profile
    relative to its own average, so dense material does not drift toward the kernel mean)."""
    # CQT chroma: STFT chroma at n_fft=2048 leaks a C into C#/B (bins wider than a semitone
    # below ~300 Hz), which the kernel then reads as minor-2nd clashes
    c = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP)
    c = uniform_filter1d(c, k, axis=1, mode="nearest")
    c = c - c.mean(axis=0, keepdims=True)
    return c / (np.linalg.norm(c, axis=0, keepdims=True) + EPS)


def _harmonic_clash(a, b, mix_r, sr, beat_s, tau_s):
    """Saturating key-clash penalty: 1 - exp(-sum_t w_t * clash_t * hop/sr / tau).

    clash_t = clip((CONS_OK - cons_t) / (CONS_OK + 1), 0, 1) with cons_t = cA . K . cB, so
    compatible material costs ~0; w_t = min/max of the two sides' RMS where both are active.
    """
    ra, rb, mr = _frames(_rms_env(a), _rms_env(b), mix_r)
    both = _active(ra, mr) & _active(rb, mr)
    if not both.any():
        return 0.0
    weight = np.where(both, np.minimum(ra, rb) / np.maximum(np.maximum(ra, rb), EPS), 0.0)
    k = max(1, int(round(beat_s * sr / HOP)))
    ca, cb = _smooth_chroma(a, sr, k), _smooth_chroma(b, sr, k)
    n = min(ca.shape[1], cb.shape[1], len(weight))
    ca, cb, weight = ca[:, :n], cb[:, :n], weight[:n]
    consonance = np.einsum("it,ij,jt->t", ca, CONSONANCE_KERNEL, cb)
    clash = np.clip((CONS_OK - consonance) / (CONS_OK + 1.0), 0.0, 1.0)
    clash_s = float(np.sum(weight * clash)) * HOP / sr
    return float(1.0 - np.exp(-clash_s / tau_s))


# --------------------------------------------------------------------------- control / intent


def _beat_alignment(a_sum, sr, downbeats_n, bar_n):
    """Mean over B's downbeats of how close A's strongest nearby onset is to the downbeat;
    NaN (not measurable) with fewer than ALIGN_MIN_DOWNBEATS measurable downbeats."""
    if len(downbeats_n) == 0 or len(a_sum) < FRAME:
        return float("nan")
    env = librosa.onset.onset_strength(y=a_sum, sr=sr, hop_length=ONSET_HOP)
    top = float(env.max(initial=0.0))
    if top < EPS:
        return float("nan")  # A has no onsets at all: not measurable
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
    return float(np.mean(vals)) if len(vals) >= ALIGN_MIN_DOWNBEATS else float("nan")


def _window_downbeats(result, b) -> np.ndarray:
    """Sample positions in the window of B's downbeats (B's lead-in starts at b_start_s)."""
    pos = np.round((np.asarray(b.downbeats, dtype=float) - result.b_start_s) * result.sr)
    return pos[(pos >= 0) & (pos < result.window_n)].astype(int)


def intent_curve(rise_db: float) -> float:
    """0 for no rise, 1 for +3..+12 dB, tapering to 0 at +24 dB."""
    up = np.clip(rise_db / INTENT_FULL_DB, 0.0, 1.0)
    taper = np.clip((rise_db - INTENT_TAPER_DB) / INTENT_TAPER_SPAN, 0.0, 1.0)
    return float(np.clip(up - taper, 0.0, 1.0))


def _intent_bonus(mix, window_n, post_n, bar_n):
    if post_n <= 0 or window_n <= 0:
        return 0.0
    n2 = int(round(INTENT_BARS * bar_n))
    n2 = window_n if n2 <= 0 else min(n2, window_n)
    rise = loud_db(mix[window_n:window_n + post_n]) - loud_db(mix[window_n - n2:window_n])
    return intent_curve(rise)


# --------------------------------------------------------------------------- evaluate


def evaluate(result, recipe, ctx, control: bool = True) -> dict:
    """``control=False`` skips the control metric (weight 0, reported as NaN): training needs
    only the reward."""
    sr, w = result.sr, result.window_n
    bar_s = _bar_s(result)
    mix = _mono(result.mix)
    window = mix[:w]
    landing = mix[:w + int(round(LANDING_LOOKAHEAD_BARS * bar_s * sr))]
    a_lanes = {k: _mono(v)[:w] for k, v in result.a_lanes.items()}
    b_lanes = {k: _mono(v)[:w] for k, v in result.b_lanes.items()}
    a_harm = sum(a_lanes[k] for k in HARMONIC_LANES)
    b_harm = sum(b_lanes[k] for k in HARMONIC_LANES)
    mix_r = _rms_env(window)
    tau = CLASH_TAU_BARS * bar_s
    a, b = ctx.a, ctx.b

    m = {
        "beat_alignment": (_beat_alignment(sum(a_lanes.values()), sr,
                                           _window_downbeats(result, b), result.bar_n)
                           if control else float("nan")),
        "harmonic_clash_penalty": _harmonic_clash(a_harm, b_harm, mix_r, sr,
                                                  bar_s / BEATS_PER_BAR,
                                                  HARMONIC_TAU_BARS * bar_s),
        "camelot_score": float(camelot_score(camelot_distance(
            a.camelot, shift_camelot(b.camelot, recipe.key_shift)))),
        "energy_score": _energy_score(landing, sr),
        "spectral_score": _spectral_score(window, sr),
        "loudness_score": _loudness_score(landing, sr),
        "dip_penalty": _dip_penalty(window, sr, bar_s * sr / BEATS_PER_BAR),
        "vocal_overlap_penalty": _overlap(a_lanes["vocals"], b_lanes["vocals"], mix_r, sr, tau),
        "bass_overlap_penalty": _overlap(a_lanes["bass"], b_lanes["bass"], mix_r, sr, tau),
        "highlight_bonus": float(min(b.entries[recipe.entry_choice].score, 1.0)),
        "intent_bonus": _intent_bonus(mix, w, result.post_n, bar_s * sr),
        "exit_score": float(a.exits[recipe.exit_choice].score),
        "key_shift_cost": float(abs(recipe.key_shift)),
    }
    # a NaN metric (not measurable, e.g. beat_alignment) contributes nothing
    m["final_reward"] = float(sum((-1.0 if k in PENALTIES else 1.0) * wt * m[k]
                                  for k, wt in WEIGHTS.items() if np.isfinite(m[k])))
    return m
