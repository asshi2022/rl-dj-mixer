"""Audio files the UIs offer: the project folder, `library/` and the FMA subset."""
from __future__ import annotations

import csv
from pathlib import Path

AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
DEFAULT_DIRS = (".", "library", "data/fma/tracks")
FMA_MANIFEST = "data/fma/manifest.csv"


def _manifest_labels(manifest: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    p = Path(manifest)
    if not p.is_file():
        return labels
    try:
        with open(p, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                tid = str(row.get("track_id", "")).strip()
                if tid:
                    labels[tid.zfill(6)] = f"{row.get('artist', '')} – {row.get('title', '')}"
    except (OSError, csv.Error):
        pass
    return labels


def list_library(dirs=DEFAULT_DIRS, manifest: str = FMA_MANIFEST) -> list[tuple[str, str]]:
    """(label, path) of audio files in `dirs`; FMA files get "Artist – Title" labels."""
    labels = _manifest_labels(manifest)
    items = []
    for d in dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        for f in sorted(p.iterdir()):
            if f.is_file() and f.suffix.lower() in AUDIO_EXT:
                items.append((labels.get(f.stem.zfill(6), f.name), str(f)))
    return items
