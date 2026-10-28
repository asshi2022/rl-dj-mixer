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

        fig, ax = plt.subplots(figsize=(14, 4))
        ax.plot(t, mix, linewidth=0.3, color="grey", alpha=0.6)
        ax.plot(env_t, a_env, color="red", linewidth=2, label="A (out)")
        ax.plot(env_t, b_env, color="blue", linewidth=2, label="B (in)")

        for x in bar_grid_times(duration, target_bpm):
            ax.axvline(x, color="black", linestyle=":", linewidth=0.5, alpha=0.4)

        xt = crossover_time(a_env, b_env, sr)
        if xt is not None:
            ax.axvline(xt, color="green", linestyle="--", linewidth=2, label="crossover")

        ax.legend(loc="upper right")
        ax.set_xlabel("seconds")
        ax.set_title(f"Transition — {recipe.length_bars} bars @ {target_bpm:.0f} BPM")
        fig.tight_layout()
        fig.savefig(output_file)
        plt.close(fig)
        return output_file


def _mmss(s: float) -> str:
    m, sec = divmod(int(round(s)), 60)
    return f"{m:02d}:{sec:02d}"


class StitchOverviewBuilder:
    """Whole-stitch waveform: A red, transition red->blue gradient, B blue, cue markers."""

    BINS = 3000

    def build(self, result, output_file="stitch_overview.png") -> str:
        sr = result.sr
        y = np.abs(np.asarray(result.audio, dtype=np.float32))
        y = y.max(axis=1) if y.ndim == 2 else y
        n = len(y)
        bins = max(1, min(self.BINS, n))
        edges = np.linspace(0, n, bins + 1).astype(int)
        peaks = np.array([y[a:b].max() if b > a else 0.0 for a, b in zip(edges[:-1], edges[1:])])
        t = (edges[:-1] + edges[1:]) / 2 / sr
        start, land = result.out_start_s, result.out_landing_s
        red, blue = np.array([0.85, 0.15, 0.15]), np.array([0.15, 0.3, 0.85])
        frac = np.clip((t - start) / max(land - start, 1e-9), 0.0, 1.0)
        colors = [tuple(red * (1 - f) + blue * f) for f in frac]
        width = (n / sr) / bins

        fig, ax = plt.subplots(figsize=(14, 3))
        ax.bar(t, peaks, width=width, color=colors, linewidth=0)
        ax.bar(t, -peaks, width=width, color=colors, linewidth=0)
        ax.axvspan(start, land, color="grey", alpha=0.12)
        top = ax.get_ylim()[1]
        for x, label in ((start, f"exit A {_mmss(result.a_exit_s)}"),
                         (land, f"drop B {_mmss(result.b_landing_s)}")):
            ax.axvline(x, color="black", linestyle="--", linewidth=1)
            ax.text(x, top, " " + label, va="top", ha="left", fontsize=9)
        ax.set_xlim(0, n / sr)
        ax.set_xlabel("seconds (stitched output)")
        ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(output_file)
        plt.close(fig)
        return output_file
