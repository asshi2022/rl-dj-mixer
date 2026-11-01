"""The songs a mix can use: YouTube videos and local files."""
from __future__ import annotations

import hashlib
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..rl_dj.library import DEFAULT_DIRS, FMA_MANIFEST, list_library
from . import youtube
from .audio_files import TrackError, check_duration, duration_of, read_json, to_flac, write_json

LIBRARY_LIMIT = 60


@dataclass(frozen=True)
class Track:
    """A song that is on disk and ready to be mixed."""
    path: str
    title: str


class TrackStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.youtube_dir = self.root / "data" / "youtube"
        self.upload_dir = self.root / "data" / "uploads"

    def _saved(self, directory: Path) -> list[dict]:
        """Downloads/uploads, newest first."""
        files = sorted(directory.glob("*.flac"), key=lambda f: f.stat().st_mtime, reverse=True)
        out = []
        for f in files:
            meta = read_json(f.with_suffix(".json"))
            if meta:
                out.append({"source": "local", "id": str(f), "title": meta.get("title", f.stem),
                            "channel": meta.get("channel", ""), "duration": meta.get("duration")})
        return out

    def _all(self) -> list[dict]:
        files = list_library([str(self.root / d) for d in DEFAULT_DIRS],
                             str(self.root / FMA_MANIFEST))
        return [*self._saved(self.upload_dir), *self._saved(self.youtube_dir),
                *({"source": "local", "id": path, "channel": "", "duration": None,
                  "title": Path(path).stem if label == Path(path).name else label}
                  for label, path in files)]

    def library(self, query: str = "", limit: int = LIBRARY_LIMIT) -> dict:
        """Local tracks whose title or channel has every word of `query`."""
        words = query.casefold().split()
        found = [t for t in self._all()
                 if all(w in f"{t['title']} {t['channel']}".casefold() for w in words)]
        return {"total": len(found), "tracks": found[:limit]}

    def add_upload(self, filename: str, stream) -> dict:
        """Store an uploaded file as FLAC, named by its content (the same file is kept once)."""
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        title = Path(filename.replace("\\", "/")).stem or "Uploaded track"
        with tempfile.TemporaryDirectory(prefix="tmp_", dir=self.upload_dir) as tmp:
            source, digest = Path(tmp) / "source", hashlib.sha1()
            with open(source, "wb") as f:
                while chunk := stream.read(1 << 20):
                    digest.update(chunk)
                    f.write(chunk)
            target = self.upload_dir / f"{digest.hexdigest()}.flac"
            if not target.is_file():
                flac = Path(tmp) / "audio.flac"
                to_flac(source, flac)
                check_duration(duration_of(flac), title)
                os.replace(flac, target)
            meta = {"title": title, "channel": "", "duration": duration_of(target)}
            write_json(target.with_suffix(".json"), meta)
        return {"source": "local", "id": str(target), **meta}

    def resolve(self, source: str, track_id: str, progress=None) -> Track:
        """The chosen song as a file on disk; downloads it when needed."""
        if source == "youtube":
            path = youtube.download(track_id, self.youtube_dir, progress)
            return Track(str(path), (read_json(path.with_suffix(".json")) or {})["title"])
        # only files the library lists: the API must not open arbitrary paths
        match = next((t for t in self._all() if t["id"] == track_id), None)
        if source != "local" or match is None:
            raise TrackError("This track is not in your files any more. Pick another one.")
        seconds = duration_of(Path(track_id))
        if seconds is not None:
            check_duration(seconds, match["title"])
        return Track(track_id, match["title"])
