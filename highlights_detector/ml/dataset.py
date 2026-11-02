"""Build the track dataset from the FMA subset: select, separate, analyse, clean, store.

    python -m highlights_detector.ml.dataset --tracks 400

Interrupt it at any time: finished and rejected tracks are skipped on the next run.
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..rl_dj.pitch import pitch_shift
from ..rl_dj.recipe import KEY_SHIFTS, LANES
from ..rl_dj.track_analysis import PROJECT_ROOT, SEARCH_SR, analyze_track, load_lanes
from ..separator import write_stems
from .memory import LowMemory, free_gb, is_low
from .store import ML_ROOT, head_length, save_track

FMA = PROJECT_ROOT / "data" / "fma"
MAX_PER_ARTIST = 3  # 1857 tracks come from 628 artists, some with 39 tracks
SPLITS = (("train", 0.70), ("val", 0.15), ("test", 0.15))
MIN_STEADY = 0.80  # share of beat intervals that must fit the track's tempo
STEADY_TOL = 0.06
MIN_FREE_GB = 10
SELECT_TOTAL = 600  # size of the fixed random selection; --tracks takes a prefix of it


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.casefold()).strip()


def select(rows: list[dict], n: int, seed: int = 0) -> list[dict]:
    """n tracks with the subset's genre mix: at most MAX_PER_ARTIST per artist, no repeated
    titles, whole artists assigned to one split. The order is random, so any prefix is a fair
    sample."""
    rng = np.random.default_rng(seed)
    rows = [rows[i] for i in rng.permutation(len(rows))]
    per_artist: dict[str, int] = {}
    seen, pool = set(), []
    for r in rows:
        artist, title = _norm(r["artist"]), _norm(r["title"])
        if (artist, title) in seen or per_artist.get(artist, 0) >= MAX_PER_ARTIST:
            continue
        seen.add((artist, title))
        per_artist[artist] = per_artist.get(artist, 0) + 1
        pool.append({**r, "artist_key": artist})
    total = {g: sum(r["genre_top"] == g for r in rows) for g in {r["genre_top"] for r in rows}}
    room = {g: int(round(n * c / len(rows))) for g, c in total.items()}
    chosen = []
    for r in pool:
        if room[r["genre_top"]] > 0:
            room[r["genre_top"]] -= 1
            chosen.append(r)
    count = {name: 0 for name, _ in SPLITS}
    split_of: dict[str, str] = {}
    for r in chosen:
        artist = r["artist_key"]
        if artist not in split_of:  # the split furthest below its share takes the artist
            done = sum(count.values()) + 1
            split_of[artist] = max(SPLITS, key=lambda s: s[1] * done - count[s[0]])[0]
        r["split"] = split_of[artist]
        count[r["split"]] += 1
    return chosen


def steady_share(beats) -> float:
    """Share of beat intervals within STEADY_TOL of the median or of its half / double (the
    tracker may switch to another metrical level)."""
    ibi = np.diff(np.asarray(beats, dtype=float))
    if len(ibi) < 8:
        return 0.0
    rel = ibi / np.median(ibi)
    ok = np.min([np.abs(rel / k - 1.0) for k in (0.5, 1.0, 2.0)], axis=0) <= STEADY_TOL
    return float(ok.mean())


class _Reject(Exception):
    pass


class _Stems:
    """`analyze_track`'s separator interface over stems that already exist."""

    def __init__(self, directory: Path):
        self.directory = directory

    def stem_dir(self, _song) -> Path:
        return self.directory


def _song(row: dict) -> Path:
    return FMA / "tracks" / f"{row['track_id'].zfill(6)}.mp3"


def _separate(row: dict, tmp: Path) -> Path:
    directory = tmp / row["track_id"]
    write_stems(_song(row), directory)
    return directory


def _heads(t, lanes: dict) -> dict:
    """B's beginning at every key shift; Rubber Band runs as a separate program, so four
    lanes are shifted at a time."""
    n = head_length(t, lanes)
    jobs = [(s, lane) for s in KEY_SHIFTS for lane in LANES]
    with ThreadPoolExecutor(4) as pool:
        done = list(pool.map(lambda j: pitch_shift(lanes[j[1]][:n], SEARCH_SR, j[0]), jobs))
    heads: dict = {s: {} for s in KEY_SHIFTS}
    for (s, lane), y in zip(jobs, done):
        heads[s][lane] = y
    return heads


def _store(row: dict, stems: Path, root: Path) -> dict:
    try:
        t = analyze_track(str(_song(row)), separator=_Stems(stems), cache_dir=None)
    except ValueError as error:
        raise _Reject(str(error)) from error
    if t.grid_backend != "beat_this":
        raise _Reject("no beat grid")
    steady = steady_share(t.beats)
    if steady < MIN_STEADY:
        raise _Reject("unsteady tempo")
    if not t.entries or not t.exits:
        raise _Reject("no entry or exit points")
    lanes = load_lanes(t, SEARCH_SR, mono=True)
    save_track(root / "tracks" / row["track_id"], t, lanes, _heads(t, lanes))
    return {"bpm": round(t.bpm, 2), "camelot": t.camelot, "steady": round(steady, 3),
            "n_bars": t.n_bars, "n_exits": len(t.exits), "n_entries": len(t.entries)}


INDEX_FIELDS = ("track_id", "split", "genre_top", "artist", "title", "license", "duration",
                "bpm", "camelot", "steady", "n_bars", "n_exits", "n_entries")


def _append(path: Path, fields, row: dict) -> None:
    new = not path.exists()
    with open(path, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build(n: int, root: Path = ML_ROOT, log=print) -> None:
    """Process the first ``n`` selected tracks that are not done yet."""
    root.mkdir(parents=True, exist_ok=True)
    index, rejected = root / "index.csv", root / "rejected.csv"
    done = {r["track_id"] for r in read_csv(index) + read_csv(rejected)}
    # the selection does not depend on n: a longer run only adds tracks
    todo = [r for r in select(read_csv(FMA / "manifest.csv"), SELECT_TOTAL)[:n]
            if r["track_id"] not in done]
    tmp = root / "tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    log(f"dataset: {len(todo)} tracks to process, {len(done)} done before")
    t0 = time.time()
    with ThreadPoolExecutor(1) as gpu:  # stems of the next track while this one is analysed
        ahead = {}
        for k, row in enumerate(todo):
            for nxt in todo[k:k + (2 if free_gb() > 3 else 1)]:
                if nxt["track_id"] not in ahead:
                    ahead[nxt["track_id"]] = gpu.submit(_separate, nxt, tmp)
            if shutil.disk_usage(root).free < MIN_FREE_GB * 2 ** 30:
                raise RuntimeError(f"less than {MIN_FREE_GB} GB left on the disk")
            if is_low():  # the models hold gigabytes: only ending the process frees them
                raise LowMemory(f"{free_gb():.1f} GB free")
            try:
                info = _store(row, ahead.pop(row["track_id"]).result(), root)
                _append(index, INDEX_FIELDS, {**row, **info})
            except _Reject as why:
                _append(rejected, ("track_id", "split", "artist", "title", "reason"),
                        {**row, "reason": str(why)})
            except Exception as error:  # a broken file must not stop the night
                traceback.print_exc()
                _append(rejected, ("track_id", "split", "artist", "title", "reason"),
                        {**row, "reason": f"error: {type(error).__name__}"})
            shutil.rmtree(tmp / row["track_id"], ignore_errors=True)
            if (k + 1) % 10 == 0 or k + 1 == len(todo):
                log(f"dataset: {k + 1}/{len(todo)}, {(time.time() - t0) / (k + 1):.1f} s/track")
    shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", type=int, default=400)
    build(p.parse_args().tracks)


if __name__ == "__main__":
    main()
