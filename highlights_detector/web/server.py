"""HTTP API and page of the web mixer."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..rl_dj.track_analysis import CACHE_ROOT, PROJECT_ROOT
from . import youtube
from .audio_files import TrackError
from .jobs import MixJobs
from .tracks import TrackStore

STATIC = Path(__file__).parent / "static"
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


def file_name(job: dict, kind: str) -> str:
    """"A + B.mp3" without characters that Windows forbids in file names."""
    name = f"{job['a']['title'][:80]} + {job['b']['title'][:80]}"
    return re.sub(r'[<>:"/\\|?*\x00-\x1f\s]+', " ", name).strip(" .") + f".{kind}"


def create_app(store: TrackStore | None = None, jobs: MixJobs | None = None) -> FastAPI:
    store = store or TrackStore(PROJECT_ROOT)
    jobs = jobs or MixJobs(CACHE_ROOT / "mixes", store.resolve)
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
        return {"id": jobs.submit(request.a.model_dump(), request.b.model_dump())}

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
