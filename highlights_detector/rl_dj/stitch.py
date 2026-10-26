"""Final stitched render and the analyse -> search -> render pipeline (spec 2.2, 2.7).

The output is one track at 44 100 Hz stereo::

    A original [0, exit)  ++  transition window (stems)  ++  B original [landing, end)

B's part is pitch-shifted when ``key_shift != 0``. Both joins are 20 ms equal-gain (linear)
crossfades that do not change the length: at the exit A's original keeps playing for 20 ms
while the window fades in; at the landing the window's post-roll (plain B stems) fades into
B's original file. The two sides of each join are the same music (stems vs the file they
were separated from), so the gains sum to 1 rather than their powers: an equal-power fade
would bump correlated material by up to +3 dB. Each side's stems are first level-matched
to its original file. One peak scale (attenuation only) is applied to the whole output.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .optimizer import search
from .pitch import pitch_available, pitch_shift
from .recipe import Recipe
from .render import PairContext, RenderResult, _median_bar_s, render_window
from .track_analysis import SEARCH_SR, TrackAnalysis, analyze_track, load_lanes, load_mix

FINAL_SR = 44100
SEAM_S = 0.020  # crossfade length at both joins
PEAK = 0.98
SHIFT_PAD_BARS = 1  # B's tail is pitch-shifted from 1 bar before the drop (rubberband onset)
SPANS = ("full", "preview")
LEVEL_MATCH_RANGE = (0.7, 1.4)  # stems -> original gain per side, clipped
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
    metrics: dict  # reward components of the winner's search-rate (22 050 Hz mono) render
    window: RenderResult  # search-rate window of the winner (zoom plot)
    a: TrackAnalysis
    b: TrackAnalysis
    beatmatched: bool
    pitch_enabled: bool
    top: list  # Best.top: list[tuple[reward, Recipe, metrics]]
    length_bars: int = 0  # effective L of the final render
    markers: dict = field(default_factory=dict)  # render_stitch's markers (gains, peak, ...)


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    """Crop or zero-pad (n, 2) audio to exactly n samples, float32."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) >= n:
        return y[:n]
    return np.pad(y, [(0, n - len(y)), (0, 0)])


def _xfade(out_sig: np.ndarray, in_sig: np.ndarray) -> np.ndarray:
    """Equal-gain (linear) crossfade of two equal-length (n, 2) signals of the same music;
    sample 0 is pure out_sig."""
    t = (np.arange(len(out_sig), dtype=np.float32) / max(len(out_sig), 1))[:, None]
    return out_sig * (1.0 - t) + in_sig * t


def _rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))) if len(y) else 0.0


def _match_gain(original: np.ndarray, stems: np.ndarray) -> float:
    """Gain that brings the stems' sum to the original's RMS, clipped to LEVEL_MATCH_RANGE."""
    num, den = _rms(original), _rms(stems)
    if num <= 1e-9 or den <= 1e-9:  # silence on either side: nothing to match
        return 1.0
    return float(np.clip(num / den, *LEVEL_MATCH_RANGE))


def _assemble(res: RenderResult, ctx: PairContext, key_shift: int, span: str,
              context_bars: int) -> tuple[np.ndarray, dict]:
    a, b, sr = ctx.a, ctx.b, res.sr
    wn, pn = res.window_n, res.post_n
    a_exit_n = int(round(res.a_start_s * sr))
    b_land_n = int(round(res.b_landing_s * sr))
    len_b = int(round(b.duration * sr))
    if span == "preview":  # context in each track's own bars
        a_from = max(0, a_exit_n - int(round(context_bars * _median_bar_s(a) * sr)))
        b_to = max(b_land_n, min(len_b, b_land_n + int(round(context_bars * res.bar_n))))
    else:
        a_from, b_to = 0, len_b
    xf = int(round(SEAM_S * sr))

    # A's window source span in A: L/m of A's bars, stretched by 1/ctx.ratio onto the window
    src_n = max(1, int(round(wn * ctx.ratio)) if res.beatmatched else wn)
    # A's original up to the exit, plus what plays under the first seam / sets the level
    xa = min(xf, wn)
    a_n = max(xa, src_n)
    a_part = _fit(load_mix(a, sr, False, a_from / sr, (a_exit_n + a_n) / sr),
                  a_exit_n + a_n - a_from)
    head, a_after = a_part[:a_exit_n - a_from], a_part[a_exit_n - a_from:]
    a_raw = sum(load_lanes(a, sr, False, a_exit_n / sr, (a_exit_n + src_n) / sr).values())
    gain_a = _match_gain(a_after[:len(a_raw)], a_raw)  # both stop where A ends

    # B's original from the drop; shifted from a bar earlier so the onset transient is cut
    pad = int(round(SHIFT_PAD_BARS * res.bar_n)) if key_shift != 0 else 0
    b0 = max(0, b_land_n - pad)
    b_src = load_mix(b, sr, False, b0 / sr, b_to / sr)
    if key_shift != 0:
        b_src = pitch_shift(b_src, sr, key_shift)
    tail = _fit(b_src[b_land_n - b0:], b_to - b_land_n).copy()
    b_sum = sum(res.b_lanes.values())
    n_cmp = min(pn, len(tail))  # post-roll: plain (shifted) B stems vs B's (shifted) file
    gain_b = _match_gain(tail[:n_cmp], b_sum[wn:wn + n_cmp])

    # level-matched window; the post-roll is part of B's lanes, so gain_b covers it too
    mix = (gain_a * sum(res.a_lanes.values()) + gain_b * b_sum).astype(np.float32)
    body = mix[:wn].copy()
    body[:xa] = _xfade(a_after[:xa], body[:xa])
    xb = min(xf, pn, len(tail))
    tail[:xb] = _xfade(mix[wn:wn + xb], tail[:xb])

    audio = np.concatenate([head, body, tail]).astype(np.float32)
    level = np.max(np.abs(audio), axis=1) if len(audio) else np.zeros(1, np.float32)
    peak_i = int(np.argmax(level))
    peak = float(level[peak_i])
    scale = PEAK / peak if peak > PEAK else 1.0
    if scale < 1.0:
        audio *= np.float32(scale)
        lim = _PEAK_F32  # float32(0.98) rounds up: clip the last ulp so the bound holds
        np.clip(audio, -lim, lim, out=audio)
    out_start = a_exit_n - a_from
    markers = {
        "a_exit_s": float(res.a_start_s), "b_landing_s": float(res.b_landing_s),
        "out_start_s": out_start / sr, "out_landing_s": (out_start + wn) / sr,
        "sr": sr, "span": span, "key_shift": int(key_shift),
        "beatmatched": bool(res.beatmatched), "length_bars": int(res.length_bars),
        "gain_a": gain_a, "gain_b": gain_b,
        "peak_scale": float(scale), "peak_s": peak_i / sr,  # where the raw peak was
    }
    return audio, markers


def render_stitch(recipe: Recipe, a: TrackAnalysis, b: TrackAnalysis, span: str = "full",
                  context_bars: int = 8) -> tuple[np.ndarray, dict]:
    """Final-quality stitch of A into B; returns ((n, 2) float32 audio, markers).

    ``span="preview"`` keeps ``context_bars`` of A's bars before the window and of B's bars
    after the landing. A preview is a separate output and is scaled by its own peak, so it
    can be slightly louder than the same passage in the full render.
    """
    if span not in SPANS:
        raise ValueError(f"span must be one of {SPANS}, got {span!r}")
    if recipe.key_shift != 0 and not pitch_available():
        recipe = replace(recipe, key_shift=0)  # no rubberband: B plays at its own key
    ctx = PairContext.build(a, b, sr=FINAL_SR, mono=False, quality="final")
    res = render_window(recipe, ctx)
    return _assemble(res, ctx, recipe.key_shift, span, context_bars)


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
        pitch_enabled=pitch_available(), top=best.top, length_bars=m["length_bars"],
        markers=m,
    )


# --------------------------------------------------------------------------- CLI


def _mmss(s: float) -> str:
    ms = int(round(s * 1000.0))  # round first: 59.9996 -> 01:00.000, never 00:60.000
    m, rem = divmod(ms, 60_000)
    return f"{m:02d}:{rem / 1000.0:06.3f}"


def _check_output(p: argparse.ArgumentParser, out: Path) -> None:
    """Fail before any analysis/search if the output file cannot be written."""
    import os
    import tempfile

    import soundfile as sf

    fmt = out.suffix.lstrip(".").upper()
    if fmt not in sf.available_formats():
        p.error(f"unsupported output format {out.suffix or '(none)'!r} "
                f"(soundfile writes e.g. .wav, .mp3, .flac, .ogg)")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, probe = tempfile.mkstemp(dir=out.parent, suffix=".probe")
        os.close(fd)
        os.remove(probe)
    except OSError as e:
        p.error(f"output directory {str(out.parent)!r} is not writable: {e}")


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
    _check_output(p, out)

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
    sf.write(str(out), res.audio, res.sr)
    elapsed = time.perf_counter() - t0
    print(f"output        {out}")
    print(f"final_reward  {float(res.metrics['final_reward']):.4f}")
    print(f"A exit        {_mmss(res.a_exit_s)} (in A)")
    print(f"B landing     {_mmss(res.b_landing_s)} (in B)")
    print(f"out start     {_mmss(res.out_start_s)}")
    print(f"out landing   {_mmss(res.out_landing_s)}")
    print(f"length_bars   {res.length_bars}")
    print(f"beatmatched   {res.beatmatched}")
    print(f"key_shift     {res.recipe.key_shift} (pitch enabled: {res.pitch_enabled})")
    m = res.markers
    print(f"level match   A x{m['gain_a']:.3f}, B x{m['gain_b']:.3f}")
    print(f"peak scale    x{m['peak_scale']:.3f} (raw peak at {_mmss(m['peak_s'])})")
    print(f"elapsed       {elapsed:.1f} s")
    return res


if __name__ == "__main__":
    main()
