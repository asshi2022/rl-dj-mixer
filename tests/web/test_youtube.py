import json

import numpy as np
import pytest
import soundfile as sf
from yt_dlp.utils import DownloadError

from highlights_detector.web import youtube
from highlights_detector.web.audio_files import TrackError

VID = "4Adsq94IGfU"


class FakeYDL:
    """Stands in for YoutubeDL: returns `info`, "downloads" a short WAV."""
    info: dict = {}
    error = None
    downloads = 0

    def __init__(self, options):
        self.options = options

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def extract_info(self, target, download):
        FakeYDL.target = target
        if self.error:
            raise self.error
        return self.info

    def process_ie_result(self, info, download):
        FakeYDL.downloads += 1
        for hook in self.options["progress_hooks"]:
            hook({"downloaded_bytes": 50, "total_bytes": 100})
        sf.write(self.options["outtmpl"].replace("%(ext)s", "wav"),
                 np.zeros((22050, 2), np.float32), 22050)


@pytest.fixture
def ydl(monkeypatch):
    monkeypatch.setattr(youtube, "YoutubeDL", FakeYDL)
    FakeYDL.info = {"id": VID, "title": "Пісня", "channel": "Гурт", "duration": 200}
    FakeYDL.error, FakeYDL.downloads = None, 0
    return FakeYDL


@pytest.mark.parametrize("link", [
    f"https://www.youtube.com/watch?v={VID}&list=PL123&index=4",
    f"https://music.youtube.com/watch?v={VID}", f"https://youtu.be/{VID}?si=abc",
    f"youtube.com/shorts/{VID}", f" www.youtube.com/watch?v={VID} ",
])
def test_video_id_from_links(link):
    assert youtube.video_id(link) == VID


def test_video_id_is_none_for_a_query():
    assert youtube.video_id("lil peep star shopping") is None


@pytest.mark.parametrize("link", [
    "https://open.spotify.com/track/1", "https://www.youtube.com/playlist?list=PL1",
    "https://youtube.com.evil.example/watch?v=" + VID, "https://www.youtube.com/",
])
def test_video_id_refuses_other_links(link):
    with pytest.raises(TrackError):
        youtube.video_id(link)


def test_search_drops_what_cannot_be_mixed(ydl):
    ydl.info = {"entries": [
        {"id": VID, "title": "Song", "uploader": "Band", "duration": 200},
        {"id": "AAAAAAAAAAA", "title": "Live radio", "duration": None},
        {"id": "SSSSSSSSSSS", "title": "Short", "duration": 59},
        {"id": "LLLLLLLLLLL", "title": "10 hours", "duration": 36000},
        {"id": "UCchannelchannelchannel1", "title": "Band"}, None]}
    assert youtube.search("song") == [
        {"source": "youtube", "id": VID, "title": "Song", "channel": "Band", "duration": 200}]
    assert ydl.target == "ytsearch12:song"


def test_link_to_a_too_long_video_says_why(ydl):
    ydl.info = {**ydl.info, "duration": 3600}
    with pytest.raises(TrackError, match="longer than 15 minutes"):
        youtube.search("https://youtu.be/" + VID)


def test_search_error_is_readable(ydl):
    ydl.error = DownloadError(f"\x1b[0;31mERROR:\x1b[0m [youtube] {VID}: Video unavailable")
    with pytest.raises(TrackError, match="^YouTube did not answer: Video unavailable$"):
        youtube.search("https://youtu.be/" + VID)


def test_download_writes_flac_once(ydl, tmp_path):
    seen = []
    path = youtube.download(VID, tmp_path, seen.append)
    assert path == tmp_path / f"{VID}.flac"
    info = sf.info(str(path))
    assert (info.samplerate, info.channels, info.subtype) == (44100, 2, "PCM_16")
    assert json.loads((tmp_path / f"{VID}.json").read_text("utf-8"))["title"] == "Пісня"
    assert seen == [0.45, 1.0]
    youtube.download(VID, tmp_path)
    assert ydl.downloads == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == [f"{VID}.flac", f"{VID}.json"]


@pytest.mark.parametrize("seconds", [None, 30, 3600])
def test_download_checks_the_length_first(ydl, tmp_path, seconds):
    ydl.info = {**ydl.info, "duration": seconds}
    with pytest.raises(TrackError):
        youtube.download(VID, tmp_path)
    assert ydl.downloads == 0 and not list(tmp_path.iterdir())
