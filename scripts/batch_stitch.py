"""Batch-render stitches for listening checkpoints.

    python scripts/batch_stitch.py --tracks DIR [--pairs 8] [--seed 0] [--n-samples 120]
                                   [--out cache/batch/<timestamp>] [--previews-only]

Writes per pair ``NN_<A>__<B>.mp3`` (full) and ``NN_<A>__<B>_preview.mp3``, plus
``summary.csv`` and ``summary.md``. A failing pair is recorded and the batch continues.
``--previews-only`` renders and writes only the preview (``out_start`` is then the
transition start in the preview file).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import random
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
ALL_PAIRS_MAX = 4


def discover_tracks(directory) -> list[Path]:
    """Non-recursive audio files in ``directory``, excluding ``*highlight*`` clips."""
    d = Path(directory)
    return sorted(p for p in d.iterdir()
                  if p.is_file() and p.suffix.lower() in AUDIO_EXTS
                  and "highlight" not in p.name.lower())


def select_pairs(tracks: list, n_pairs: int, seed: int = 0) -> list[tuple]:
    """All ordered pairs for <= 4 tracks, else ``n_pairs`` distinct random ordered pairs."""
    every = list(itertools.permutations(tracks, 2))
    if len(tracks) <= ALL_PAIRS_MAX:
        return every
    return random.Random(seed).sample(every, min(n_pairs, len(every)))


def _mmss(s: float) -> str:
    s = max(0.0, float(s))
    return f"{int(s // 60)}:{int(s % 60):02d}"


def load_manifest(tracks_dir) -> dict:
    """{track stem -> 'artist - title'} from ``manifest.csv`` next to the FMA tracks dir."""
    for cand in (Path(tracks_dir).parent / "manifest.csv", Path(tracks_dir) / "manifest.csv"):
        if cand.exists():
            out = {}
            with open(cand, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    try:
                        out[f"{int(row['track_id']):06d}"] = f"{row['artist']} - {row['title']}"
                    except (KeyError, ValueError):
                        continue
            return out
    return {}


FIXED_COLS = ["pair", "a_path", "b_path", "a_name", "b_name", "bpm_a", "bpm_b",
              "camelot_a", "camelot_b", "grid_a", "grid_b", "beatmatched", "length_bars",
              "key_shift", "a_exit", "b_landing", "out_start"]
TAIL_COLS = ["flag", "elapsed_s", "error"]
GRID_CHECK_MEDIAN_MS = 30.0  # beat-matched but A's beats this far off B's: suspect the grid
GRID_CHECK_P90_MS = 50.0
GRID_FLAG = "CHECK GRID"


def _num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def grid_flag(row: dict) -> str:
    """Tripwire: a beat-matched render whose A beats (mapped into the window) sit far from
    B's beats -- median > GRID_CHECK_MEDIAN_MS or p90 > GRID_CHECK_P90_MS -- probably has a
    bad grid. NaN / missing offsets (not measurable) never flag."""
    if str(row.get("beatmatched")) != "True":
        return ""
    med, p90 = _num(row.get("grid_offset_ms")), _num(row.get("grid_offset_p90_ms"))
    return GRID_FLAG if med > GRID_CHECK_MEDIAN_MS or p90 > GRID_CHECK_P90_MS else ""


def run_pair(idx, a, b, stitch_fn, manifest, n_samples, seed, out_dir, previews_only,
             render_fn=None, write_fn=None) -> dict:
    """Stitch one pair, write files, return the summary row. Never raises."""
    row = {"pair": idx, "a_path": str(a), "b_path": str(b),
           "a_name": manifest.get(Path(a).stem, ""), "b_name": manifest.get(Path(b).stem, ""),
           "error": ""}
    t0 = time.perf_counter()
    try:
        base = f"{idx:02d}_{Path(a).stem}__{Path(b).stem}"
        if previews_only:  # the search's winner is rendered once, as the preview span
            res = stitch_fn(str(a), str(b), n_samples=n_samples, seed=seed, span="preview")
            write_fn(Path(out_dir) / f"{base}_preview.mp3", res.audio, res.sr)
        else:
            res = stitch_fn(str(a), str(b), n_samples=n_samples, seed=seed)
            write_fn(Path(out_dir) / f"{base}.mp3", res.audio, res.sr)
            prev, _ = render_fn(res.recipe, res.a, res.b, span="preview")
            write_fn(Path(out_dir) / f"{base}_preview.mp3", prev, res.sr)
        row.update(bpm_a=f"{res.a.bpm:.2f}", bpm_b=f"{res.b.bpm:.2f}",
                   camelot_a=res.a.camelot, camelot_b=res.b.camelot,
                   grid_a=res.a.grid_backend, grid_b=res.b.grid_backend,
                   beatmatched=res.beatmatched, length_bars=res.length_bars,
                   key_shift=res.recipe.key_shift, a_exit=_mmss(res.a_exit_s),
                   b_landing=_mmss(res.b_landing_s), out_start=_mmss(res.out_start_s))
        markers = getattr(res, "markers", None) or {}
        for k in ("grid_offset_ms", "grid_offset_p90_ms"):
            row[k] = f"{_num(markers.get(k)):.1f}"
        for k, v in res.metrics.items():
            try:
                row[k] = f"{float(v):.4f}"
            except (TypeError, ValueError):
                row[k] = v
    except Exception as e:  # noqa: BLE001 - the batch must continue
        row["error"] = f"{type(e).__name__}: {e}"
    row["elapsed_s"] = f"{time.perf_counter() - t0:.1f}"
    return row


def write_summary(rows: list[dict], out_dir) -> None:
    out_dir = Path(out_dir)
    rows = [{**r, "flag": grid_flag(r)} for r in rows]
    metric_cols = sorted({k for r in rows for k in r} - set(FIXED_COLS) - set(TAIL_COLS))
    cols = FIXED_COLS + metric_cols + TAIL_COLS
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)
    lines = ["# Batch stitch summary", "",
             "Listening: jump to `out_start` in each full file, or play the `_preview` file.",
             f"`{GRID_FLAG}`: beat-matched but A's beats are off B's beats by a median "
             f"> {GRID_CHECK_MEDIAN_MS:.0f} ms or p90 > {GRID_CHECK_P90_MS:.0f} ms "
             "(suspect beat grid).", "",
             "| pair | A -> B | bpm | keys | beatmatched | L | shift | final_reward | out_start "
             "| grid offset ms (median / p90) | flag |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        name = f"{Path(r['a_path']).stem} -> {Path(r['b_path']).stem}"
        if r.get("error"):
            lines.append(f"| {r['pair']:02d} | {name} | FAILED: {r['error']} | | | | | | | | |")
            continue
        lines.append(f"| {r['pair']:02d} | {name} | {r['bpm_a']} / {r['bpm_b']} | "
                     f"{r['camelot_a']} / {r['camelot_b']} | {r['beatmatched']} | "
                     f"{r['length_bars']} | {r['key_shift']} | {r.get('final_reward', '')} | "
                     f"{r['out_start']} | {r.get('grid_offset_ms', '')} / "
                     f"{r.get('grid_offset_p90_ms', '')} | {r['flag']} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Batch stitch for listening checkpoints.")
    p.add_argument("--tracks", required=True)
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-samples", type=int, default=120)
    p.add_argument("--out", default=None)
    p.add_argument("--only", default=None,
                   help="comma-separated file stems to keep (e.g. when --tracks . also holds stem wavs)")
    p.add_argument("--previews-only", action="store_true")
    args = p.parse_args(argv)

    sys.path.insert(0, str(ROOT))
    import soundfile as sf

    from highlights_detector.rl_dj.stitch import render_stitch, stitch_tracks

    tracks = discover_tracks(args.tracks)
    if args.only:
        keep = {x.strip() for x in args.only.split(",")}
        tracks = [t for t in tracks if t.stem in keep]
    if len(tracks) < 2:
        p.error(f"need at least 2 audio files in {args.tracks!r}, found {len(tracks)}")
    pairs = select_pairs(tracks, args.pairs, args.seed)
    out_dir = Path(args.out) if args.out else (
        ROOT / "cache" / "batch" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(args.tracks)

    def write(path, audio, sr):
        sf.write(str(path), audio, sr)

    rows = []
    for i, (a, b) in enumerate(pairs, 1):
        print(f"[{i}/{len(pairs)}] {a.stem} -> {b.stem}", flush=True)
        row = run_pair(i, a, b, stitch_tracks, manifest, args.n_samples, args.seed,
                       out_dir, args.previews_only, render_fn=render_stitch, write_fn=write)
        print(f"   {'FAILED ' + row['error'] if row['error'] else 'ok'} "
              f"({row['elapsed_s']} s)", flush=True)
        rows.append(row)
        write_summary(rows, out_dir)
    failed = sum(1 for r in rows if r["error"])
    print(f"done: {len(rows) - failed} ok, {failed} failed -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
