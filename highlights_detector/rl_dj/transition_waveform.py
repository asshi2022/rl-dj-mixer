from __future__ import annotations

import librosa
import matplotlib

matplotlib.use("Agg")  # headless, server-side
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .recipe import BEATS_PER_BAR  # noqa: E402

HOP = 512


def _env(y, sr, hop=HOP):
    return librosa.feature.rms(y=y, hop_length=hop)[0]


def crossover_time(a_env, b_env, sr, hop=HOP):
    """Time (s) of the last frame where B rises to overtake A; None if it never does."""
    n = min(len(a_env), len(b_env))
    diff = np.asarray(b_env[:n], dtype=float) - np.asarray(a_env[:n], dtype=float)
    if n < 2:
        return None
    crossings = np.where((diff[:-1] < 0) & (diff[1:] >= 0))[0]
    if len(crossings) == 0:
        return None
    return (int(crossings[-1]) + 1) * hop / sr


def bar_grid_times(duration_s, target_bpm):
    bar_sec = 60.0 / target_bpm * BEATS_PER_BAR
    times, x = [], 0.0
    while x <= duration_s + 1e-9:
        times.append(x)
        x += bar_sec
    return times


class TransitionWaveformBuilder:
    """Mixed waveform with A fade-out / B fade-in envelopes, bar grid, crossover."""

    def build(self, result, recipe, target_bpm, output_file="transition_waveform.png") -> str:
        sr, mix = result.sr, result.mix
        a_env = _env(sum(result.a_lanes.values()), sr)
        b_env = _env(sum(result.b_lanes.values()), sr)
        t = np.linspace(0, len(mix) / sr, len(mix))
        env_t = np.arange(len(a_env)) * HOP / sr
        duration = len(mix) / sr

        plt.figure(figsize=(14, 4))
        plt.plot(t, mix, linewidth=0.3, color="grey", alpha=0.6)
        plt.plot(env_t, a_env, color="red", linewidth=2, label="A (out)")
        plt.plot(env_t, b_env, color="blue", linewidth=2, label="B (in)")

        for x in bar_grid_times(duration, target_bpm):
            plt.axvline(x, color="black", linestyle=":", linewidth=0.5, alpha=0.4)

        xt = crossover_time(a_env, b_env, sr)
        if xt is not None:
            plt.axvline(xt, color="green", linestyle="--", linewidth=2, label="crossover")

        plt.legend(loc="upper right")
        plt.xlabel("seconds")
        plt.title(f"Transition — {recipe.length_bars} bars @ {target_bpm:.0f} BPM")
        plt.tight_layout()
        plt.savefig(output_file)
        plt.close()
        return output_file
