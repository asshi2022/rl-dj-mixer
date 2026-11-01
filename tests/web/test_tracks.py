import io

import numpy as np
import pytest
import soundfile as sf

from highlights_detector.web.audio_files import TrackError
from highlights_detector.web.tracks import TrackStore


def wav(seconds: float) -> io.BytesIO:
    buf = io.BytesIO()
    t = np.arange(int(seconds * 8000)) / 8000
    sf.write(buf, 0.1 * np.sin(2 * np.pi * 220 * t), 8000, format="WAV")
    buf.seek(0)
    return buf


def test_upload_is_stored_once_and_listed(tmp_path):
    store = TrackStore(tmp_path)
    first = store.add_upload("Моя пісня.wav", wav(70))
    assert store.add_upload("Моя пісня.wav", wav(70)) == first
    assert first["title"] == "Моя пісня" and first["duration"] == pytest.approx(70, abs=0.1)
    assert store.library("ПІСНЯ")["tracks"] == [first]
    assert store.library("other") == {"total": 0, "tracks": []}
    track = store.resolve("local", first["id"])
    assert (track.path, track.title) == (first["id"], "Моя пісня")


def test_bad_uploads_leave_nothing_behind(tmp_path):
    store = TrackStore(tmp_path)
    for name, data in (("notes.txt", io.BytesIO(b"not audio")), ("short.wav", wav(5))):
        with pytest.raises(TrackError):
            store.add_upload(name, data)
    assert not list(store.upload_dir.iterdir())


def test_resolve_opens_only_library_files(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    outside = tmp_path / "secret.wav"
    outside.write_bytes(wav(70).read())
    store = TrackStore(root)
    for path in (str(outside), str(root / ".." / "secret.wav")):
        with pytest.raises(TrackError):
            store.resolve("local", path)
    (root / "song.wav").write_bytes(wav(70).read())
    assert store.resolve("local", str(root / "song.wav")).title == "song"


def test_library_is_limited(tmp_path):
    for i in range(5):
        (tmp_path / f"{i}.mp3").write_bytes(b"x")
    found = TrackStore(tmp_path).library(limit=3)
    assert found["total"] == 5 and len(found["tracks"]) == 3
