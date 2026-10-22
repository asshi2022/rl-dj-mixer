"""Download a genre-balanced subset of full-length FMA tracks (fma_full) by size budget.

Only fma_full holds untrimmed tracks (small/medium/large are 30 s clips), and the whole
archive is ~879 GiB, so individual members are pulled out of the remote zip with HTTP
range requests. Re-running resumes: files already on disk with the right size are skipped.

Usage:
    venv/Scripts/python.exe scripts/download_fma_subset.py --target-gb 15
"""
from __future__ import annotations

import argparse
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
from remotezip import RemoteZip

FULL_URL = "https://os.unil.cloud.switch.ch/fma/fma_full.zip"
GENRE_SHARE = {"Electronic": 0.5, "Hip-Hop": 0.3, "Pop": 0.2}
MIN_DURATION_S, MAX_DURATION_S = 120, 420
MIN_BIT_RATE = 192_000


def member_name(track_id: int) -> str:
    tid = f"{track_id:06d}"
    return f"fma_full/{tid[:3]}/{tid}.mp3"


def select(tracks_csv: Path, sizes: dict[str, int], budget: int) -> pd.DataFrame:
    t = pd.read_csv(tracks_csv, index_col=0, header=[0, 1], low_memory=False)
    tr = t["track"].copy()
    tr["artist"] = t["artist"]["name"]
    tr["member"] = [member_name(i) for i in tr.index]
    tr["size"] = tr["member"].map(sizes)
    ok = (
        tr["genre_top"].isin(GENRE_SHARE)
        & tr["duration"].between(MIN_DURATION_S, MAX_DURATION_S)
        & (tr["bit_rate"] >= MIN_BIT_RATE)
        & tr["size"].notna()
    )
    tr = tr[ok]

    picked = []
    for genre, share in GENRE_SHARE.items():
        pool = tr[tr["genre_top"] == genre].sort_values("listens", ascending=False)
        within = pool[pool["size"].cumsum() <= budget * share]
        picked.append(within)
    out = pd.concat(picked)
    return out[["genre_top", "artist", "title", "duration", "bit_rate", "listens",
                "license", "member", "size"]]


_local = threading.local()


def _zip() -> RemoteZip:
    # One RemoteZip per worker thread: opening one re-reads the ~100k-entry central directory.
    if not hasattr(_local, "zip"):
        _local.zip = RemoteZip(FULL_URL)
    return _local.zip


def fetch(member: str, dest_root: Path) -> Path:
    dest = dest_root / Path(member).name
    tmp = dest.with_suffix(".part")
    # Members are bzip2-compressed; zipfile decompresses while streaming.
    with _zip().open(member) as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, length=1 << 20)
    tmp.replace(dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-gb", type=float, default=15.0)
    ap.add_argument("--metadata", default="data/fma/fma_metadata/tracks.csv")
    ap.add_argument("--out", default="data/fma/tracks")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("reading fma_full central directory...")
    with RemoteZip(FULL_URL) as z:
        sizes = {i.filename: i.file_size for i in z.infolist()}

    chosen = select(Path(args.metadata), sizes, int(args.target_gb * 1024**3))
    chosen.to_csv(out.parent / "manifest.csv")
    print(chosen["genre_top"].value_counts().to_string())
    print(f"{len(chosen)} tracks, {chosen['size'].sum() / 1024**3:.1f} GiB")

    todo = [m for m, s in zip(chosen["member"], chosen["size"])
            if not ((out / Path(m).name).exists() and (out / Path(m).name).stat().st_size == s)]
    print(f"{len(todo)} to download")

    done = failed = 0
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, m, out): m for m in todo}
        for f in as_completed(futures):
            try:
                f.result()
                done += 1
            except Exception as error:  # keep going; a re-run retries failures
                failed += 1
                print("FAILED", futures[f], error)
            if (done + failed) % 50 == 0:
                print(f"{done + failed}/{len(todo)} (failed {failed})", flush=True)
    print(f"finished: {done} downloaded, {failed} failed")


if __name__ == "__main__":
    main()
