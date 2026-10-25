import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest

from highlights_detector.rl_dj import reward as reward_mod
from highlights_detector.rl_dj.recipe import LANES
from highlights_detector.rl_dj.render import PairContext, RenderResult, render_window
from highlights_detector.rl_dj.reward import WEIGHTS, _energy_score, evaluate
from highlights_detector.rl_dj.track_analysis import Cue
from tests.rl_dj.conftest import SR, make_recipe

KEYS = {
    "beat_alignment", "harmonic_clash_penalty", "camelot_score", "energy_score",
    "spectral_score", "loudness_score", "vocal_overlap_penalty", "bass_overlap_penalty",
    "highlight_bonus", "intent_bonus", "exit_score", "key_shift_cost", "final_reward",
}
BAR_N = 2.0 * SR  # 120 BPM
PITCH = {"C": 261.63, "E": 329.63, "F#": 369.99, "G": 392.00, "A#": 466.16, "B": 493.88,
         "C#": 277.18, "D": 293.66}


# --------------------------------------------------------------------------- builders


def _quiet(n):
    return np.zeros(n, dtype=np.float32)


def _tone(freq, n, amp=0.3):
    return (amp * np.sin(2 * np.pi * freq * np.arange(n) / SR)).astype(np.float32)


def _rich(freq, n, amp=0.1, partials=4):
    """A tone with harmonics (so its chroma has the 5th/3rd, like a real instrument)."""
    t = np.arange(n) / SR
    y = sum(amp / k * np.sin(2 * np.pi * freq * k * t) for k in range(1, partials + 1))
    return y.astype(np.float32)


def _chord(names, n):
    return sum(_rich(PITCH[x], n) for x in names).astype(np.float32)


def _ctx(a_camelot="8B", b_camelot="8B", exit_score=1.0, entry_score=1.0, n_bars=16):
    downbeats = np.arange(n_bars) * BAR_N / SR
    a = SimpleNamespace(camelot=a_camelot, exits=[Cue(0.0, 0, exit_score, "phrase")])
    b = SimpleNamespace(camelot=b_camelot, entries=[Cue(0.0, 0, entry_score, "drop")],
                        downbeats=downbeats)
    return SimpleNamespace(a=a, b=b, sr=SR, beatmatched=True)


def _result(a_lanes, b_lanes, window_n, post_n=0):
    """RenderResult from per-lane arrays of length window_n + post_n (A zero in post-roll)."""
    mix = (sum(a_lanes.values()) + sum(b_lanes.values())).astype(np.float32)
    return RenderResult(mix=mix, a_lanes=a_lanes, b_lanes=b_lanes, sr=SR, window_n=window_n,
                        post_n=post_n, bar_n=BAR_N, length_bars=int(round(window_n / BAR_N)))


def _silent_lanes(n):
    return {l: _quiet(n) for l in LANES}


def _pair_result(n=int(4 * BAR_N)):
    a = {l: _tone(200 + 50 * i, n, 0.1) for i, l in enumerate(LANES)}
    b = {l: _tone(260 + 50 * i, n, 0.1) for i, l in enumerate(LANES)}
    return _result(a, b, n)


# --------------------------------------------------------------------------- tests


def test_keys_exact():
    m = evaluate(_pair_result(), make_recipe(), _ctx())
    assert set(m) == KEYS
    assert all(isinstance(v, float) and np.isfinite(v) for v in m.values())
    assert set(WEIGHTS) == KEYS - {"final_reward"}
    assert WEIGHTS["beat_alignment"] == 0.0


def test_final_reward_is_weighted_sum():
    m = evaluate(_pair_result(), make_recipe(), _ctx())
    total = sum((-1.0 if k in reward_mod.PENALTIES else 1.0) * w * m[k]
                for k, w in WEIGHTS.items())
    assert m["final_reward"] == pytest.approx(total)


def test_intent_bonus_rewards_drop():
    w, p = int(4 * BAR_N), int(2 * BAR_N)
    a, b = _silent_lanes(w + p), _silent_lanes(w + p)
    quiet, loud = _tone(523, w + p, 0.05), _tone(523, w + p, 0.05 * 10 ** (12 / 20))
    b["other"] = np.concatenate([quiet[:w], loud[w:]])
    drop = evaluate(_result(a, b, w, p), make_recipe(), _ctx())["intent_bonus"]
    b["other"] = quiet
    flat = evaluate(_result(a, b, w, p), make_recipe(), _ctx())["intent_bonus"]
    assert drop > 0.9
    assert flat < 0.1


def test_harmonic_clash_higher_for_tritone():
    n = int(4 * BAR_N)

    def clash(b_root):
        a, b = _silent_lanes(n), _silent_lanes(n)
        a["other"] = _chord(["C", "E", "G"], n)
        triads = {"F#": ["F#", "A#", "C#"], "G": ["G", "B", "D"]}
        b["other"] = _chord(triads[b_root], n)
        return evaluate(_result(a, b, n), make_recipe(), _ctx())["harmonic_clash_penalty"]

    tritone, fifth = clash("F#"), clash("G")
    assert tritone > fifth
    assert 0.0 <= fifth <= tritone <= 1.0


def test_harmonic_clash_zero_when_one_side_silent():
    n = int(4 * BAR_N)
    a, b = _silent_lanes(n), _silent_lanes(n)
    a["other"] = _chord(["C", "E", "G"], n)
    m = evaluate(_result(a, b, n), make_recipe(), _ctx())
    assert m["harmonic_clash_penalty"] == pytest.approx(0.0, abs=1e-6)


def test_vocal_overlap_penalised():
    n = int(4 * BAR_N)
    a, b = _silent_lanes(n), _silent_lanes(n)
    a["vocals"] = _tone(330, n)
    clean = evaluate(_result(a, dict(b), n), make_recipe(), _ctx())
    b["vocals"] = _tone(392, n)
    clash = evaluate(_result(a, b, n), make_recipe(), _ctx())
    assert clash["vocal_overlap_penalty"] > clean["vocal_overlap_penalty"]
    assert clash["final_reward"] < clean["final_reward"]


def test_overlaps_ignore_post_roll():
    # B's vocals in the post-roll overlap nothing (A is silent there by construction)
    w, p = int(4 * BAR_N), int(2 * BAR_N)
    a, b = _silent_lanes(w + p), _silent_lanes(w + p)
    a["vocals"] = np.concatenate([_tone(330, w), _quiet(p)])
    b["vocals"] = np.concatenate([_quiet(w), _tone(392, p)])
    m = evaluate(_result(a, b, w, p), make_recipe(), _ctx())
    assert m["vocal_overlap_penalty"] == pytest.approx(0.0, abs=1e-6)


def _ramp_signal(rise_at, n=SR * 4):
    base = (0.2 * np.sin(2 * np.pi * 220 * np.arange(n) / SR)).astype(np.float32)
    env = np.ones(n, dtype=np.float32)
    start = int(rise_at * n)
    end = min(n, start + int(0.5 * SR))
    env[start:end] = np.linspace(1.0, 3.0, end - start)
    env[end:] = 3.0
    return (base * env).astype(np.float32)


def test_landing_rise_forgiven():
    # A rise into the landing (a build into the drop) sounds natural; the same rise
    # mid-window is a bump. The energy term must forgive only the landing-zone rise.
    tail = _energy_score(_ramp_signal(0.8), SR)
    mid = _energy_score(_ramp_signal(0.4), SR)
    assert tail > mid
    # ... and only rises: a drop in energy near the landing is not forgiven
    fall = _energy_score(_ramp_signal(0.8)[::-1].copy(), SR)
    assert tail > fall


def test_camelot_score_uses_shifted_key():
    res = _pair_result()
    # B=8B shifted +1 semitone -> 3B; A=3B matches exactly
    m = evaluate(res, make_recipe(key_shift=1), _ctx(a_camelot="3B", b_camelot="8B"))
    assert m["camelot_score"] == 1.0
    m0 = evaluate(res, make_recipe(key_shift=0), _ctx(a_camelot="3B", b_camelot="8B"))
    assert m0["camelot_score"] == 0.0


def test_key_shift_cost_lowers_reward():
    # 6A vs 8B, 3B (8B+1) and 1B (8B-1) are all >= 3 steps apart: camelot_score 0 for all
    res = _pair_result()
    ctx = _ctx(a_camelot="6A", b_camelot="8B")
    by_shift = {s: evaluate(res, make_recipe(key_shift=s), ctx) for s in (-1, 0, 1)}
    assert {m["camelot_score"] for m in by_shift.values()} == {0.0}
    assert by_shift[0]["key_shift_cost"] == 0.0
    assert by_shift[1]["key_shift_cost"] == by_shift[-1]["key_shift_cost"] == 1.0
    for s in (-1, 1):
        assert by_shift[s]["final_reward"] == pytest.approx(
            by_shift[0]["final_reward"] - WEIGHTS["key_shift_cost"])


def test_exit_and_highlight_scores_from_cues():
    res = _pair_result()
    m = evaluate(res, make_recipe(), _ctx(exit_score=0.4, entry_score=1.25))
    assert m["exit_score"] == pytest.approx(0.4)
    assert m["highlight_bonus"] == 1.0  # vocal+drop cues (1.25) are capped
    lo = evaluate(res, make_recipe(), _ctx(exit_score=0.1, entry_score=0.3))
    assert lo["highlight_bonus"] == pytest.approx(0.3)
    assert lo["final_reward"] < m["final_reward"]


def _clicks(times_s, n, amp=0.5, length_s=0.01):
    y = np.zeros(n, dtype=np.float32)
    k = int(length_s * SR)
    burst = (amp * np.exp(-np.arange(k) / (k / 5))).astype(np.float32)
    for t in times_s:
        i = int(round(t * SR))
        seg = burst[: max(0, min(k, n - i))]
        y[i:i + len(seg)] = seg
    return y


def test_beat_alignment_measures_a_onsets_on_b_downbeats():
    n = int(8 * BAR_N)
    beat_s = BAR_N / SR / 4
    beats = np.arange(0.0, n / SR - 1e-6, beat_s)

    def align(offset_s):
        a, b = _silent_lanes(n), _silent_lanes(n)
        a["drums"] = _clicks(beats + offset_s, n)
        return evaluate(_result(a, b, n), make_recipe(), _ctx())["beat_alignment"]

    on_grid, off_grid = align(0.0), align(beat_s / 2)  # off: A's hits between B's beats
    assert on_grid > 0.9
    assert off_grid < 0.5


def test_beat_alignment_on_rendered_beatmatched_pair(track_factory):
    a = track_factory(name="a", clicks=True)
    b = track_factory(name="b", clicks=True)
    ctx = PairContext.build(a, b)
    res = render_window(make_recipe(length_bars=8), ctx)
    m = evaluate(res, make_recipe(length_bars=8), ctx)
    assert set(m) == KEYS
    assert m["beat_alignment"] > 0.9


def test_stereo_result_evaluates():
    res = _pair_result()
    st = lambda y: np.stack([y, 0.5 * y], axis=1)
    res2 = RenderResult(mix=st(res.mix), a_lanes={k: st(v) for k, v in res.a_lanes.items()},
                        b_lanes={k: st(v) for k, v in res.b_lanes.items()}, sr=SR,
                        window_n=res.window_n, post_n=0, bar_n=BAR_N)
    m = evaluate(res2, make_recipe(), _ctx())
    assert all(np.isfinite(v) for v in m.values())


def test_loudness_score_without_pyloudnorm(monkeypatch):
    monkeypatch.setitem(sys.modules, "pyloudnorm", None)
    monkeypatch.setitem(sys.modules, "pyloudnorm.iirfilter", None)
    sig = (0.2 * np.sin(2 * np.pi * 220 * np.arange(SR * 2) / SR)).astype(np.float32)
    score = reward_mod._loudness_score(sig, SR)
    assert isinstance(score, float)
    assert 0.0 < score <= 1.0


def test_loudness_score_prefers_steady_level():
    n = SR * 8
    steady = _tone(220, n, 0.2)
    jumpy = steady * np.where((np.arange(n) // (SR // 2)) % 2 == 0, 1.0, 0.25).astype(np.float32)
    assert reward_mod._loudness_score(steady, SR) > reward_mod._loudness_score(jumpy, SR)


def test_evaluate_fast(track_factory):
    # 128 BPM -> 16 bars = 30 s window
    a = track_factory(name="a", bpm=128.0, n_bars=40, entries=(20,), exits=(4,), clicks=True)
    b = track_factory(name="b", bpm=128.0, n_bars=40, entries=(20,), exits=(4,), clicks=True)
    ctx = PairContext.build(a, b)
    recipe = make_recipe(length_bars=16)
    res = render_window(recipe, ctx)
    assert res.window_n / SR == pytest.approx(30.0, abs=0.05)
    evaluate(res, recipe, ctx)  # warm-up (librosa / numba caches)
    t0 = time.perf_counter()
    evaluate(res, recipe, ctx)
    assert time.perf_counter() - t0 < 1.0


def test_loudness_fast():
    sig = _tone(220, SR * 30, 0.2)
    reward_mod._loudness_score(sig, SR)
    t0 = time.perf_counter()
    reward_mod._loudness_score(sig, SR)
    assert time.perf_counter() - t0 < 0.3


def test_beat_alignment_measured_not_assumed_on_fallback(track_factory):
    # 85.7 vs 142.9 BPM is not beat-matchable: A plays unstretched, its hits miss B's grid
    a = track_factory(name="a", bpm=85.7, clicks=True)
    b = track_factory(name="b", bpm=142.9, n_bars=40, clicks=True)
    ctx = PairContext.build(a, b)
    assert not ctx.beatmatched
    recipe = make_recipe(length_bars=4)
    m = evaluate(render_window(recipe, ctx), recipe, ctx)
    assert m["beat_alignment"] < 0.5


def test_overlap_penalty_independent_of_level():
    n = int(4 * BAR_N)
    a, b = _silent_lanes(n), _silent_lanes(n)
    a["vocals"], b["vocals"] = _tone(330, n), _tone(392, n)
    a["bass"], b["bass"] = _tone(55, n), _tone(65, n)
    loud = evaluate(_result(a, b, n), make_recipe(), _ctx())
    quiet = evaluate(_result({k: 0.1 * v for k, v in a.items()},
                             {k: 0.1 * v for k, v in b.items()}, n), make_recipe(), _ctx())
    for k in ("vocal_overlap_penalty", "bass_overlap_penalty"):
        assert loud[k] == pytest.approx(quiet[k], rel=1e-3)
        assert 0.1 < loud[k] <= 1.0
