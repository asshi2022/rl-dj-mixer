import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from highlights_detector.web import server, youtube
from highlights_detector.web.audio_files import TrackError
from highlights_detector.web.jobs import MixJobs, loudness_of, stage_text
from highlights_detector.web.listening import ListeningTest
from highlights_detector.web.tracks import Track, TrackStore

A = {"source": "youtube", "id": "AAAAAAAAAAA", "title": "a"}
B = {"source": "youtube", "id": "BBBBBBBBBBB", "title": "b"}
SR = 8000


def fake_result():
    side = SimpleNamespace(bpm=120.04, tonic=9, mode="minor")
    fades = {s: {"vocals": (0.0, 0.5)} for s in "ab"}
    t = np.arange(4 * SR) / SR
    audio = np.stack([0.5 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1).astype(np.float32)
    return SimpleNamespace(audio=audio, sr=SR, out_start_s=1.0, out_landing_s=2.0, length_bars=8,
                           beatmatched=True, recipe=SimpleNamespace(key_shift=-1), a=side, b=side,
                           metrics={"final_reward": 8.1234, "beat_alignment": float("nan")},
                           window=SimpleNamespace(fades=fades))


def fake_stitch(path_a, path_b, progress, method="search"):
    progress(0.5, "Searching: sample 3/120, best reward 1.0")
    return fake_result()


def fake_resolve(source, track_id, progress=None):
    return Track(f"/x/{track_id}.flac", f"Пісня: {track_id[0]}?")


@pytest.fixture
def make(tmp_path):
    def build(**kw):
        args = {"resolve": fake_resolve, "stitch": fake_stitch, **kw}
        jobs = MixJobs(tmp_path / "mixes", **args)
        app = server.create_app(TrackStore(tmp_path), jobs, trained=tmp_path / "trained",
                                suggest=lambda analysis: [{"after": analysis}],
                                listening=ListeningTest(tmp_path / "listening"))
        return TestClient(app), jobs
    return build


def wait(client, job_id):
    for _ in range(400):
        job = client.get(f"/api/mixes/{job_id}").json()
        if job["status"] in ("done", "error"):
            return job
        time.sleep(0.05)
    raise AssertionError(f"job did not finish: {job}")


def test_mix_from_request_to_files(make, tmp_path):
    client, _ = make()
    job_id = client.post("/api/mixes", json={"a": A, "b": B}).json()["id"]
    job = wait(client, job_id)
    assert job["status"] == "done", job
    mix = job["mix"]
    assert (mix["duration"], mix["transition_start"], mix["transition_end"]) == (4.0, 1.0, 2.0)
    assert mix["reward"] == 8.123 and mix["parts"] == {"beat_alignment": None}
    assert mix["fades"]["a"]["vocals"] == [0.0, 0.5] and job["method"] == "search"
    assert mix["a"] == {"bpm": 120.0, "key": "A minor"} and mix["key_shift"] == -1
    part = client.get(f"/api/mixes/{job_id}/audio.mp3", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100  # seeking works
    whole = client.get(f"/api/mixes/{job_id}/audio.wav?download=true")
    assert whole.content[:4] == b"RIFF"
    assert whole.headers["content-disposition"].startswith("attachment")
    # a restarted server still has the mix
    assert MixJobs(tmp_path / "mixes", fake_resolve).get(job_id)["mix"] == mix


def test_file_name_is_valid_on_windows():
    job = {"a": {"title": 'AC/DC: "T.N.T."?'}, "b": {"title": "Пісня"}}
    assert server.file_name(job, "mp3") == "AC DC T.N.T. + Пісня.mp3"


def test_errors_reach_the_page_and_the_worker_survives(make):
    def resolve(source, track_id, progress=None):
        if track_id[0] == "A":
            raise TrackError("Video unavailable")
        return fake_resolve(source, track_id)

    client, _ = make(resolve=resolve)
    bad = client.post("/api/mixes", json={"a": A, "b": B}).json()["id"]
    assert wait(client, bad)["error"] == "Video unavailable"
    other = {**B, "id": "CCCCCCCCCCC"}
    good = client.post("/api/mixes", json={"a": B, "b": other}).json()["id"]
    assert wait(client, good)["status"] == "done"


def test_internal_errors_do_not_leak(make):
    def stitch(*_):
        raise RuntimeError("CUDA stack dump")

    client, _ = make(stitch=stitch)
    job = wait(client, client.post("/api/mixes", json={"a": A, "b": B}).json()["id"])
    assert "CUDA" not in job["error"] and job["error"].startswith("The mix failed")


def test_same_track_twice_is_refused(make):
    client, _ = make()
    answer = client.post("/api/mixes", json={"a": A, "b": A})
    assert answer.status_code == 422 and "same track" in answer.json()["detail"]
    # the same file reached through YouTube and through the library
    client, _ = make(resolve=lambda *_: Track("/x/same.flac", "t"))
    job = wait(client, client.post("/api/mixes", json={"a": A, "b": B}).json()["id"])
    assert "same track" in job["error"]


def test_second_mix_waits(make):
    gate = threading.Event()

    def stitch(*args):
        gate.wait(10)
        return fake_stitch(*args)

    client, jobs = make(stitch=stitch)
    first = jobs.submit(A, B)
    second = jobs.submit(B, A)
    try:
        assert jobs.get(second)["status"] == "queued"
    finally:
        gate.set()
    assert wait(client, first)["status"] == wait(client, second)["status"] == "done"


def test_old_mixes_are_removed(make):
    client, jobs = make(keep=1)
    first, second = jobs.submit(A, B), jobs.submit(B, A)
    wait(client, second)
    for _ in range(100):
        if jobs.get(first) is None:
            break
        time.sleep(0.02)
    assert jobs.get(first) is None and jobs.file(first, "mp3") is None
    assert jobs.file(second, "mp3") is not None


def test_unknown_mix_and_foreign_host(make):
    client, jobs = make()
    assert client.get("/api/mixes/" + "0" * 32).status_code == 404
    assert jobs.get("../../secret") is None and jobs.file("../x", "mp3") is None
    assert client.get("/api/library", headers={"Host": "evil.example"}).status_code == 400


def test_search_endpoint_shows_track_errors(make, monkeypatch):
    client, _ = make()
    answer = client.get("/api/search", params={"q": "https://example.com/x"})
    assert answer.status_code == 422 and "YouTube" in answer.json()["detail"]
    monkeypatch.setattr(youtube, "search", lambda q: [A])
    assert client.get("/api/search", params={"q": "x"}).json() == {"tracks": [A]}


def test_stage_text_and_loudness():
    assert stage_text("Searching: sample 3/120, best reward 0.1") == "Trying transitions, 3 of 120"
    assert stage_text("Searching: sample 1/1, best reward 0.1") == "Planning the transition"
    assert stage_text("Separating/analysing A") == "Listening to track A"
    audio = np.concatenate([np.full((500, 2), 0.25), np.full((500, 2), -0.5)])
    assert loudness_of(audio, bins=4) == [0.5, 0.5, 1.0, 1.0]
    assert loudness_of(np.zeros((0, 2))) == []


def test_agent_is_offered_only_when_trained(make, tmp_path):
    used = []

    def stitch(path_a, path_b, progress, method):
        used.append(method)
        return fake_result()

    client, _ = make(stitch=stitch)
    assert client.get("/api/setup").json() == {"agent": False, "suggestions": False}
    request = {"a": A, "b": B, "method": "agent"}
    assert client.post("/api/mixes", json=request).status_code == 422
    (tmp_path / "trained").mkdir()
    (tmp_path / "trained" / "policy.pt").write_bytes(b"x")
    assert client.get("/api/setup").json()["agent"] is True
    wait(client, client.post("/api/mixes", json=request).json()["id"])
    assert used == ["agent"]


def test_suggestions_wait_for_the_analysis(make, tmp_path):
    gate, analysed = threading.Event(), []

    def analyse(path):
        gate.wait(10)
        analysed.append(path)
        return path

    client, _ = make(analyse=analyse)
    (tmp_path / "trained").mkdir()
    (tmp_path / "trained" / "compat.joblib").write_bytes(b"x")
    ask = {"source": A["source"], "id": A["id"]}
    assert client.post("/api/prepare", json=A).json() == {"ready": False}
    assert client.get("/api/suggest", params=ask).json() == {"ready": False, "tracks": []}
    gate.set()
    for _ in range(200):
        answer = client.get("/api/suggest", params=ask).json()
        if answer["ready"]:
            break
        time.sleep(0.02)
    assert answer["tracks"] == [{"after": "/x/AAAAAAAAAAA.flac"}]
    assert len(analysed) == 1  # asked three times, analysed once


def test_a_mix_does_not_wait_for_tracks_chosen_before(make):
    gate, analysed = threading.Event(), []

    def analyse(path):
        gate.wait(10)
        analysed.append(path)

    client, jobs = make(analyse=analyse)
    for letter in "ACDB":
        jobs.prepare("youtube", letter * 11)
    job_id = jobs.submit(A, B)  # C and D are not needed any more
    gate.set()
    assert wait(client, job_id)["status"] == "done"
    assert [p[3] for p in analysed] == ["A", "B"]


def test_failed_analysis_is_explained_and_repeated(make, tmp_path):
    answers = [RuntimeError("CUDA stack dump"), "fine"]

    def analyse(_path):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    client, jobs = make(analyse=analyse)
    (tmp_path / "trained").mkdir()
    (tmp_path / "trained" / "compat.joblib").write_bytes(b"x")
    work = jobs.prepare("local", "x")
    with pytest.raises(RuntimeError):
        work.result(5)
    assert jobs.prepare("local", "x").result(5) == "fine"
