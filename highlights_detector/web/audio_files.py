"""FLAC files with a JSON sidecar (title, channel, duration): downloads and uploads."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import soundfile as sf

MIN_TRACK_S = 60.0
MAX_TRACK_S = 15 * 60.0


class TrackError(Exception):
    """A problem with a chosen track; the text is shown to the user as is."""


def usable_length(seconds: float | None) -> bool:
    return bool(seconds) and MIN_TRACK_S <= seconds <= MAX_TRACK_S


def check_duration(seconds: float | None, title: str) -> None:
    if not seconds:
        raise TrackError(f"“{title}” has no fixed length (a live stream?). Pick a regular track.")
    if seconds < MIN_TRACK_S:
        raise TrackError(f"“{title}” is shorter than 1 minute. Pick a longer track.")
    if seconds > MAX_TRACK_S:
        raise TrackError(f"“{title}” is longer than 15 minutes. Pick a single song.")


def duration_of(path: Path) -> float | None:
    """Length in seconds, or None when libsndfile cannot read the format (m4a)."""
    try:
        return float(sf.info(str(path)).duration)
    except sf.LibsndfileError:
        return None


def to_flac(src: Path, dst: Path) -> None:
    """Decode the first audio stream of `src` to 44.1 kHz stereo 16-bit FLAC."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0:a:0",
           "-ar", "44100", "-ac", "2", "-sample_fmt", "s16", str(dst)]
    done = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL)
    if done.returncode != 0:
        raise TrackError("This file has no audio that can be read. Try an MP3, WAV, FLAC or M4A.")


def write_json(path: Path, data: dict) -> None:
    """Replace `path` in one step, so a reader never sees half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None
