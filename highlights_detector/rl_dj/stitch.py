"""Final stitched render and the analyse -> search -> render pipeline (spec 2.2, 2.7).

The output is one track at 44 100 Hz stereo::

    A original [0, exit)  ++  transition window (stems)  ++  B original [landing, end)

B's part is pitch-shifted when ``key_shift != 0``. Both joins are 20 ms equal-power
crossfades that do not change the length: at the exit A's original keeps playing for 20 ms
while the window fades in; at the landing the window's post-roll (plain B stems) fades into
B's original file. One peak scale (attenuation only) is applied to the whole output.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .optimizer import search
from .pitch import pitch_available, pitch_shift
from .recipe import Recipe
from .render import PairContext, RenderResult, render_window
from .track_analysis import SEARCH_SR, TrackAnalysis, analyze_track, load_mix

FINAL_SR = 44100
SEAM_S = 0.020  # crossfade length at both joins
PEAK = 0.98
SHIFT_PAD_BARS = 1  # B's tail is pitch-shifted from 1 bar before the drop (rubberband onset)
SPANS = ("full", "preview")
_PEAK_F32 = np.nextafter(np.float32(PEAK), np.float32(0.0))  # largest float32 <= PEAK


@dataclass
class StitchResult:
    audio: np.ndarray  # (n, 2) float32
    sr: int
    a_exit_s: float  # where the transition starts, in A
    b_landing_s: float  # B's drop, in B
    out_start_s: float  # transition start, in the output
    out_landing_s: float  # the drop, in the output
    recipe: Recipe
    metrics: dict
    window: RenderResult  # search-rate window of the winner (zoom plot)
    a: TrackAnalysis
    b: TrackAnalysis
    beatmatched: bool
    pitch_enabled: bool
    top: list  # Best.top: list[tuple[reward, Recipe, metrics]]


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    """Crop or zero-pad (n, 2) audio to exactly n samples, float32."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) >= n:
        return y[:n]
    return np.pad(y, [(0, n - len(y)), (0, 0)])


def _xfade(out_sig: np.ndarray, in_sig: np.ndarray) -> np.ndarray:
    """Equal-power crossfade of two equal-length (n, 2) signals; sample 0 is pure out_sig."""
    t = (np.arange(len(out_sig), dtype=np.float32) / max(len(out_sig), 1))[:, None]
    return out_sig * np.cos(0.5 * np.pi * t) + in_sig * np.sin(0.5 * np.pi * t)


def _assemble(res: RenderResult, a: TrackAnalysis, b: TrackAnalysis, key_shift: int,
              span: str, context_bars: int) -> tuple[np.ndarray, dict]:
    sr = res.sr
    wn, pn = res.window_n, res.post_n
    a_exit_n = int(round(res.a_start_s * sr))
    b_land_n = int(round(res.b_landing_s * sr))
    len_b = int(round(b.duration * sr))
    if span == "preview":
        ctx_n = int(round(context_bars * res.bar_n))
        a_from = max(0, a_exit_n - ctx_n)
        b_to = max(b_land_n, min(len_b, b_land_n + ctx_n))
    else:
        a_from, b_to = 0, len_b
    xf = int(round(SEAM_S * sr))

    # A's original up to the exit, plus xa samples that keep playing under the first seam
    xa = min(xf, wn)
    a_part = _fit(load_mix(a, sr, False, a_from / sr, (a_exit_n + xa) / sr),
                  a_exit_n + xa - a_from)
    head, a_over = a_part[:a_exit_n - a_from], a_part[a_exit_n - a_from:]

    # B's original from the drop; shifted from a bar earlier so the onset transient is cut
    pad = int(round(SHIFT_PAD_BARS * res.bar_n)) if key_shift != 0 else 0
    b0 = max(0, b_land_n - pad)
    b_src = load_mix(b, sr, False, b0 / sr, b_to / sr)
    if key_shift != 0:
        b_src = pitch_shift(b_src, sr, key_shift)
    tail = _fit(b_src[b_land_n - b0:], b_to - b_land_n).copy()

    body = np.asarray(res.mix[:wn], dtype=np.float32).copy()
    body[:xa] = _xfade(a_over, body[:xa])
    xb = min(xf, pn, len(tail))
    tail[:xb] = _xfade(np.asarray(res.mix[wn:wn + xb], dtype=np.float32), tail[:xb])

    audio = np.concatenate([head, body, tail]).astype(np.float32)
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    if peak > PEAK:
        audio *= np.float32(PEAK / peak)
        lim = _PEAK_F32  # float32(0.98) rounds up: clip the last ulp so the bound holds
        np.clip(audio, -lim, lim, out=audio)
    out_start = a_exit_n - a_from
    markers = {
        "a_exit_s": float(res.a_start_s), "b_landing_s": float(res.b_landing_s),
        "out_start_s": out_start / sr, "out_landing_s": (out_start + wn) / sr,
        "sr": sr, "span": span, "key_shift": int(key_shift),
        "beatmatched": bool(res.beatmatched), "length_bars": int(res.length_bars),
    }
    return audio, markers


def render_stitch(recipe: Recipe, a: TrackAnalysis, b: TrackAnalysis, span: str = "full",
                  context_bars: int = 8) -> tuple[np.ndarray, dict]:
    """Final-quality stitch of A into B; returns ((n, 2) float32 audio, markers)."""
    if span not in SPANS:
        raise ValueError(f"span must be one of {SPANS}, got {span!r}")
    if recipe.key_shift != 0 and not pitch_available():
        recipe = replace(recipe, key_shift=0)  # no rubberband: B plays at its own key
    ctx = PairContext.build(a, b, sr=FINAL_SR, mono=False, quality="final")
    res = render_window(recipe, ctx)
    return _assemble(res, a, b, recipe.key_shift, span, context_bars)


def stitch_tracks(path_a: str, path_b: str, n_samples: int = 120, seed: int = 0,
                  progress=None) -> StitchResult:
    """Analyse both tracks, search the transition at SEARCH_SR, render the winner."""
    report = progress if progress is not None else (lambda f, t: None)
    report(0.0, "Separating/analysing A")
    a = analyze_track(path_a)
    report(0.25, "Separating/analysing B")
    b = analyze_track(path_b)
    report(0.5, "Searching")
    ctx = PairContext.build(a, b, sr=SEARCH_SR)
    best = search(ctx, n_samples=n_samples, seed=seed,
                  progress=lambda f, t: report(0.5 + 0.4 * f, f"Searching: {t}"))
    report(0.9, "Rendering")
    audio, m = render_stitch(best.recipe, a, b)
    report(1.0, "Done")
    return StitchResult(
        audio=audio, sr=FINAL_SR, a_exit_s=m["a_exit_s"], b_landing_s=m["b_landing_s"],
        out_start_s=m["out_start_s"], out_landing_s=m["out_landing_s"],
        recipe=replace(best.recipe, key_shift=m["key_shift"]), metrics=best.metrics,
        window=best.result, a=a, b=b, beatmatched=m["beatmatched"],
        pitch_enabled=pitch_available(), top=best.top,
    )


# --------------------------------------------------------------------------- CLI


def _mmss(s: float) -> str:
    return f"{int(s // 60):02d}:{s % 60:06.3f}"


def main(argv=None) -> StitchResult:
    import soundfile as sf

    p = argparse.ArgumentParser(prog="python -m highlights_detector.rl_dj.stitch",
                                description="Stitch track A into track B.")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("-o", "--out", default=None,
                   help="output .wav or .mp3 (default cache/stitch/<A>__<B>.wav)")
    p.add_argument("-n", "--n-samples", type=int, default=120)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    out = Path(args.out) if args.out else (
        Path("cache") / "stitch" / f"{Path(args.a).stem}__{Path(args.b).stem}.wav")

    t0 = time.perf_counter()
    phase = {"name": None, "t": t0}

    def progress(frac: float, text: str) -> None:
        name = text.split(":")[0]
        if name != phase["name"]:
            now = time.perf_counter()
            if phase["name"] is not None:
                print(f"  {phase['name']}: {now - phase['t']:.1f} s", flush=True)
            phase.update(name=name, t=now)

    res = stitch_tracks(args.a, args.b, n_samples=args.n_samples, seed=args.seed,
                        progress=progress)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), res.audio, res.sr)
    elapsed = time.perf_counter() - t0
    print(f"output        {out}")
    print(f"final_reward  {float(res.metrics['final_reward']):.4f}")
    print(f"A exit        {_mmss(res.a_exit_s)} (in A)")
    print(f"B landing     {_mmss(res.b_landing_s)} (in B)")
    print(f"out start     {_mmss(res.out_start_s)}")
    print(f"out landing   {_mmss(res.out_landing_s)}")
    print(f"length_bars   {res.window.length_bars}")
    print(f"beatmatched   {res.beatmatched}")
    print(f"key_shift     {res.recipe.key_shift} (pitch enabled: {res.pitch_enabled})")
    print(f"elapsed       {elapsed:.1f} s")
    return res


if __name__ == "__main__":
    main()
