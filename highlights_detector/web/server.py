"""HTTP API and page of the web mixer."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from fastapi import Body, FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..rl_dj.track_analysis import CACHE_ROOT, PROJECT_ROOT
from . import youtube
from .audio_files import TrackError, read_json
from .jobs import MixJobs
from .listening import ListeningTest
from .tracks import TrackStore

STATIC = Path(__file__).parent / "static"
TRAINED = PROJECT_ROOT / "highlights_detector" / "ml" / "trained"
MEDIA = {"mp3": "audio/mpeg", "wav": "audio/wav"}


class Choice(BaseModel):
    source: Literal["youtube", "local"]
    id: str
    title: str = ""
    channel: str = ""
    duration: float | None = None


class MixRequest(BaseModel):
    a: Choice
    b: Choice
    method: Literal["agent", "search"] = "search"


class Vote(BaseModel):
    listener: str
    pair: str
    answer: Literal["first", "second", "same"]


class Suggestions:
    """Loads the classifier and the prepared tracks at the first request."""

    def __init__(self):
        self._suggester = None

    def __call__(self, analysis) -> list[dict]:
        if self._suggester is None:
            from ..ml.serve import Suggester

            self._suggester = Suggester()
        return [{"source": "local", "id": t["path"], "title": f"{t['artist']} – {t['title']}",
                 "channel": f"{float(t['bpm']):.0f} BPM, key {t['camelot']}",
                 "duration": float(t["duration"]), "chance": t["chance"]}
                for t in self._suggester.after(analysis)]


def file_name(job: dict, kind: str) -> str:
    """"A + B.mp3" without characters that Windows forbids in file names."""
    name = f"{job['a']['title'][:80]} + {job['b']['title'][:80]}"
    return re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', " ", name).strip(" .") + f".{kind}"


def create_app(store: TrackStore | None = None, jobs: MixJobs | None = None,
               trained: Path = TRAINED, suggest=None,
               listening: ListeningTest | None = None) -> FastAPI:
    store = store or TrackStore(PROJECT_ROOT)
    jobs = jobs or MixJobs(CACHE_ROOT / "mixes", store.resolve)
    suggest = suggest or Suggestions()
    listening = listening or ListeningTest(PROJECT_ROOT / "data" / "listening")
    app = FastAPI(title="Two-track mixer")
    # the server is local only: refuse other host names (DNS rebinding)
    app.add_middleware(TrustedHostMiddleware,
                       allowed_hosts=["127.0.0.1", "localhost", "testserver"])

    @app.exception_handler(TrackError)
    def track_error(_request, error: TrackError):
        return JSONResponse({"detail": str(error)}, status_code=422)

    @app.get("/api/search")
    def search(q: str = "") -> dict:
        return {"tracks": youtube.search(q)}

    @app.get("/api/library")
    def library(q: str = "") -> dict:
        return store.library(q)

    @app.post("/api/upload")
    def upload(file: UploadFile) -> dict:
        return store.add_upload(file.filename or "", file.file)

    @app.post("/api/mixes")
    def start(request: MixRequest) -> dict:
        if (request.a.source, request.a.id) == (request.b.source, request.b.id):
            raise TrackError("A and B are the same track. Pick two different ones.")
        if request.method == "agent" and not (trained / "policy.pt").exists():
            raise TrackError("The agent is not trained yet. Choose the search.")
        return {"id": jobs.submit(request.a.model_dump(), request.b.model_dump(), request.method)}

    @app.get("/api/setup")
    def setup() -> dict:
        """What the page may offer."""
        return {"agent": (trained / "policy.pt").exists(),
                "suggestions": (trained / "compat.joblib").exists()}

    @app.post("/api/prepare")
    def prepare(choice: Choice) -> dict:
        return {"ready": jobs.prepare(choice.source, choice.id).done()}

    @app.get("/api/suggest")
    def suggestions(source: Literal["youtube", "local"], id: str) -> dict:
        """Songs that should go well after this one, once it has been analysed."""
        if not (trained / "compat.joblib").exists():
            raise TrackError("Suggestions need the trained classifier.")
        work = jobs.prepare(source, id)
        if not work.done():
            return {"ready": False, "tracks": []}
        if error := work.exception():
            raise error if isinstance(error, TrackError) else TrackError(
                "This track could not be analysed. Pick another one as A.")
        return {"ready": True, "tracks": suggest(work.result())}

    @app.get("/api/results")
    def results() -> dict:
        return read_json(trained / "results.json") or {}

    @app.post("/api/listening")
    def listen(listener: str = Body(embed=True)) -> dict:
        return {"comparisons": listening.start(listener)}

    @app.get("/api/listening/clip")
    def clip(listener: str, pair: str, which: Literal["first", "second"]):
        return FileResponse(listening.clip(listener, pair, which), media_type=MEDIA["mp3"],
                            headers={"Cache-Control": "no-store"})

    @app.post("/api/listening/votes")
    def vote(v: Vote) -> dict:
        listening.vote(v.listener, v.pair, v.answer)
        return {"saved": True}

    @app.get("/api/mixes/{job_id}")
    def state(job_id: str) -> dict:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "This mix no longer exists.")
        return job

    @app.get("/api/mixes/{job_id}/audio.{kind}")
    def audio(job_id: str, kind: str, download: bool = False):
        job, path = jobs.get(job_id), jobs.file(job_id, kind)
        if job is None or path is None:
            raise HTTPException(404, "This mix no longer exists.")
        return FileResponse(path, media_type=MEDIA[kind], filename=file_name(job, kind),
                            content_disposition_type="attachment" if download else "inline")

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="page")
    return app
