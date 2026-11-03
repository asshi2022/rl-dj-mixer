"""Mix jobs: one at a time in a worker thread, results and state on disk."""
from __future__ import annotations

import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio_files import TrackError, read_json, write_json

KEEP_MIXES = 20
WAVE_BINS = 900
N_SAMPLES = 120
AGENT_TRIES = 10  # on the test pairs its best of 10 beats the best of 30 random recipes
DOWNLOAD_SHARE = 0.15  # both tracks' downloads fill 0..0.15, the engine 0.15..0.97
ENGINE_END = 0.97
METHODS = ("agent", "search")
PITCH_NAMES = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")
_JOB_ID = re.compile(r"[0-9a-f]{32}")


def stage_text(text: str) -> str:
    """The engine's progress line in the listener's words."""
    sample = re.match(r"Searching: sample (\d+)/(\d+)", text)
    if sample:
        many = int(sample[2]) > 1
        return f"Trying transitions, {sample[1]} of {sample[2]}" if many else "Planning the transition"
    return {
        "Separating/analysing A": "Listening to track A",
        "Separating/analysing B": "Listening to track B",
        "Searching": "Trying transitions",
        "Rendering": "Putting the mix together",
        "Done": "Saving the mix",
    }.get(text, text)


def loudness_of(audio: np.ndarray, bins: int = WAVE_BINS) -> list[float]:
    """RMS level per bin, scaled so that the loudest bin is 1. Peaks would draw a solid
    block: modern masters touch full scale in nearly every bin."""
    power = np.square(audio, dtype=np.float32)
    power = power.mean(axis=1) if power.ndim == 2 else power
    if not len(power):
        return []
    starts = np.linspace(0, len(power), min(bins, len(power)), endpoint=False).astype(int)
    sizes = np.diff(starts, append=len(power))
    level = np.sqrt(np.add.reduceat(power, starts, dtype=np.float64) / sizes)
    return [round(float(v), 3) for v in level / max(float(level.max()), 1e-9)]


def number(value) -> float | None:
    """A JSON number; NaN (not measurable) and missing values become null."""
    return round(float(value), 3) if value is not None and np.isfinite(value) else None


def describe(result) -> dict:
    """What the page shows about a finished mix."""
    def side(t) -> dict:
        return {"bpm": round(float(t.bpm), 1), "key": f"{PITCH_NAMES[int(t.tonic) % 12]} {t.mode}"}

    return {
        "duration": len(result.audio) / result.sr,
        "transition_start": float(result.out_start_s),
        "transition_end": float(result.out_landing_s),
        "bars": int(result.length_bars),
        "beatmatched": bool(result.beatmatched),
        "key_shift": int(result.recipe.key_shift),
        "a": side(result.a),
        "b": side(result.b),
        "reward": number(result.metrics.get("final_reward")),
        "parts": {k: number(v) for k, v in result.metrics.items() if k != "final_reward"},
        "fades": {side: {lane: [round(float(x), 3) for x in span] for lane, span in lanes.items()}
                  for side, lanes in result.window.fades.items()},
        "loudness": loudness_of(result.audio),
    }


def encode_mp3(wav: Path, mp3: Path, title: str) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-b:a", "320k",
                    "-metadata", f"title={title}", str(mp3)],
                   check=True, stdin=subprocess.DEVNULL)


def _stitch(path_a: str, path_b: str, progress, method: str = "search"):
    from ..rl_dj.stitch import stitch_tracks  # torch etc.: only when the first mix starts

    propose = None
    if method == "agent":
        from ..ml.serve import Agent

        propose = Agent(tries=AGENT_TRIES)
    return stitch_tracks(path_a, path_b, n_samples=N_SAMPLES, progress=progress, propose=propose,
                         match_loudness=True)


def _analyse(path: str):
    from ..rl_dj.track_analysis import analyze_track

    return analyze_track(path)


class MixJobs:
    def __init__(self, root: Path, resolve, stitch=_stitch, keep: int = KEEP_MIXES,
                 analyse=_analyse):
        """`resolve(source, id, progress) -> Track`; `stitch(path_a, path_b, progress, method)`;
        `analyse(path) -> TrackAnalysis`, which caches its result on disk."""
        self.root, self.resolve, self.stitch, self.keep = Path(root), resolve, stitch, keep
        self.analyse = analyse
        self._jobs: dict[str, dict] = {}
        self._prepared: dict[tuple, Future] = {}  # (source, id) -> its analysis
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mix")  # one GPU

    def prepare(self, source: str, track_id: str) -> Future:
        """Download and analyse a chosen track before the mix is asked for. The result is a
        TrackAnalysis; calling again returns the same work, or repeats it after an error."""
        key = (source, track_id)
        with self._lock:
            work = self._prepared.get(key)
            if work is None or work.cancelled() or (work.done() and work.exception()):
                work = self._prepared[key] = self._pool.submit(
                    lambda: self.analyse(self.resolve(source, track_id, None).path))
            return work

    def _drop_waiting(self, keep: set) -> None:
        """A mix must not wait for tracks that are no longer chosen."""
        with self._lock:
            for key, work in list(self._prepared.items()):
                if key not in keep and work.cancel():
                    del self._prepared[key]

    def submit(self, a: dict, b: dict, method: str = "search") -> str:
        """`a`, `b`: {"source", "id", "title"}; returns the job id."""
        self._drop_waiting({(side["source"], side["id"]) for side in (a, b)})
        job_id = uuid.uuid4().hex
        self._jobs[job_id] = {"id": job_id, "status": "queued", "progress": 0.0,
                              "stage": "Waiting for the previous mix to finish",
                              "error": None, "a": a, "b": b, "method": method, "mix": None}
        self._pool.submit(self._run, job_id)
        return job_id

    def get(self, job_id: str) -> dict | None:
        """State of a job; finished ones are found on disk after a restart."""
        if not _JOB_ID.fullmatch(job_id):
            return None
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                return dict(job)
        return read_json(self.root / job_id / "job.json")

    def file(self, job_id: str, kind: str) -> Path | None:
        path = self.root / job_id / f"mix.{kind}"
        ok = _JOB_ID.fullmatch(job_id) and kind in ("wav", "mp3") and path.is_file()
        return path if ok else None

    def _set(self, job_id: str, **changes) -> None:
        with self._lock:
            self._jobs[job_id].update(changes)

    def _run(self, job_id: str) -> None:
        folder = self.root / job_id
        try:
            self._mix(job_id, folder)
        except Exception as error:  # the page shows it; the worker must survive
            traceback.print_exc()
            shutil.rmtree(folder, ignore_errors=True)
            text = str(error) if isinstance(error, (TrackError, ValueError)) else ""
            self._set(job_id, status="error", error=text or (
                "The mix failed. Try other tracks; details are in the server window."))

    def _mix(self, job_id: str, folder: Path) -> None:
        job = self.get(job_id)
        self._set(job_id, status="running", stage="Getting track A", started=time.time())
        tracks = []
        for i, side in enumerate(("a", "b")):
            def fetched(fraction: float, i=i) -> None:
                self._set(job_id, progress=DOWNLOAD_SHARE * (i + fraction) / 2)

            self._set(job_id, stage=f"Getting track {side.upper()}")
            track = self.resolve(job[side]["source"], job[side]["id"], fetched)
            tracks.append(track)
            self._set(job_id, **{side: {**job[side], "title": track.title}})
        if Path(tracks[0].path).resolve() == Path(tracks[1].path).resolve():
            raise TrackError("A and B are the same track. Pick two different ones.")

        def engine(fraction: float, text: str) -> None:
            self._set(job_id, stage=stage_text(text),
                      progress=DOWNLOAD_SHARE + (ENGINE_END - DOWNLOAD_SHARE) * float(fraction))

        result = self.stitch(tracks[0].path, tracks[1].path, engine, job["method"])
        self._set(job_id, stage="Saving the mix", progress=ENGINE_END)
        folder.mkdir(parents=True, exist_ok=True)
        sf.write(str(folder / "mix.wav"), result.audio, result.sr)
        encode_mp3(folder / "mix.wav", folder / "mix.mp3", f"{tracks[0].title} + {tracks[1].title}")
        done = {**self.get(job_id), "status": "done", "progress": 1.0, "stage": "Done",
                "mix": describe(result)}
        write_json(folder / "job.json", done)
        self._set(job_id, **done)
        self._prune()

    def _prune(self) -> None:
        """Keep the newest mixes only (a mix is about 100 MB)."""
        done = sorted(self.root.glob("*/job.json"), key=lambda f: f.stat().st_mtime, reverse=True)
        for meta in done[self.keep:]:
            shutil.rmtree(meta.parent, ignore_errors=True)
            with self._lock:
                self._jobs.pop(meta.parent.name, None)
