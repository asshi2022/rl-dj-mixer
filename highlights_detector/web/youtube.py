"""YouTube search and audio download through yt-dlp (local experiments only)."""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from yt_dlp import YoutubeDL
from yt_dlp.utils import DownloadError

from .audio_files import TrackError, check_duration, duration_of, read_json, to_flac, usable_length, write_json

SEARCH_LIMIT = 12
_ID = re.compile(r"[A-Za-z0-9_-]{11}")
_PATH_PREFIXES = ("shorts", "embed", "live", "v")
_OPTIONS = {"quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True,
            "js_runtimes": {"node": {}}}  # YouTube's player code needs a JS runtime


def is_video_id(text: str) -> bool:
    return _ID.fullmatch(text) is not None


def video_id(text: str) -> str | None:
    """The video id in a YouTube link; None when `text` is not a link (a search query).
    Raises TrackError for links that do not lead to one YouTube video."""
    text = text.strip()
    if re.match(r"(www\.|m\.|music\.)?(youtube\.com|youtu\.be)/", text, re.I):
        text = "https://" + text
    if not re.match(r"https?://", text, re.I):
        return None
    url = urlparse(text)
    host = (url.hostname or "").lower()
    parts = [p for p in url.path.split("/") if p]
    found = ""
    if host == "youtu.be":
        found = parts[0] if parts else ""
    elif host == "youtube.com" or host.endswith(".youtube.com"):
        if parts[:1] == ["watch"]:
            found = parse_qs(url.query).get("v", [""])[0]
        elif len(parts) >= 2 and parts[0] in _PATH_PREFIXES:
            found = parts[1]
    else:
        raise TrackError("Only YouTube links work here. Paste a YouTube link or type a song name.")
    if not is_video_id(found):
        raise TrackError("This link does not lead to a single video. Open the song and copy its link.")
    return found


def _clean(error: Exception) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", str(error))
    text = re.sub(r"^ERROR:\s*", "", text)
    return re.sub(r"^\[[\w:]+\]\s*(ytsearch\S*|[A-Za-z0-9_-]{11}):\s*", "", text).strip()


def _entry(info: dict) -> dict:
    return {
        "source": "youtube",
        "id": info["id"],
        "title": info.get("title") or info["id"],
        "channel": info.get("channel") or info.get("uploader") or "",
        "duration": info.get("duration"),
    }


def _watch_url(vid: str) -> str:
    return f"https://www.youtube.com/watch?v={vid}"


def search(text: str, limit: int = SEARCH_LIMIT) -> list[dict]:
    """Videos for a query, or the one video behind a pasted link. Videos the mixer cannot
    use (live, under 1 or over 15 minutes) are left out; for a link the reason is raised."""
    text = text.strip()
    if not text:
        return []
    vid = video_id(text)
    target = _watch_url(vid) if vid else f"ytsearch{limit}:{text}"
    try:
        with YoutubeDL({**_OPTIONS, "extract_flat": True}) as ydl:
            info = ydl.extract_info(target, download=False)
    except DownloadError as error:
        raise TrackError(f"YouTube did not answer: {_clean(error)}") from error
    entries = [info] if vid else (info.get("entries") or [])
    found = [_entry(e) for e in entries if e and is_video_id(str(e.get("id", "")))]
    if vid:
        for e in found:
            check_duration(e["duration"], e["title"])
        return found
    return [e for e in found if usable_length(e["duration"])]


def download(vid: str, directory: Path, progress=None) -> Path:
    """Audio of a video as `<directory>/<id>.flac`; downloaded once, then reused.

    Work happens in a temporary folder: an interrupted download never leaves a file that
    looks finished. `progress(fraction)` gets 0..1."""
    if not is_video_id(vid):
        raise TrackError("This is not a YouTube video.")
    report = progress or (lambda fraction: None)
    target, sidecar = directory / f"{vid}.flac", directory / f"{vid}.json"
    if target.is_file() and read_json(sidecar):
        report(1.0)
        return target

    def hook(state: dict) -> None:
        total = state.get("total_bytes") or state.get("total_bytes_estimate")
        if total:
            report(0.9 * min(1.0, state.get("downloaded_bytes", 0) / total))

    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="tmp_", dir=directory) as tmp:
        options = {**_OPTIONS, "format": "bestaudio/best", "progress_hooks": [hook],
                   "outtmpl": str(Path(tmp) / "source.%(ext)s")}
        try:
            with YoutubeDL(options) as ydl:
                info = ydl.extract_info(_watch_url(vid), download=False)
                entry = _entry(info)
                check_duration(entry["duration"], entry["title"])
                ydl.process_ie_result(info, download=True)
        except DownloadError as error:
            raise TrackError(f"YouTube download failed: {_clean(error)}") from error
        sources = [f for f in Path(tmp).glob("source.*") if f.suffix != ".part"]
        if not sources:
            raise TrackError("YouTube download failed: no audio was received.")
        flac = Path(tmp) / "audio.flac"
        to_flac(sources[0], flac)
        entry["duration"] = duration_of(flac) or entry["duration"]
        os.replace(flac, target)
        write_json(sidecar, entry)
    report(1.0)
    return target
