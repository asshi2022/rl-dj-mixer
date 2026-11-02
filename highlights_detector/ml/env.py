"""The environment: (pair of tracks, recipe) -> reward, evaluated in worker processes."""
from __future__ import annotations

import os
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .memory import is_low, wait_for_memory

WORKERS = 6  # physical cores of the laptop; 8 workers were not faster
TRACKS_OPEN = 24
METRICS = ("harmonic_clash_penalty", "camelot_score", "energy_score", "spectral_score",
           "loudness_score", "dip_penalty", "vocal_overlap_penalty", "bass_overlap_penalty",
           "highlight_bonus", "intent_bonus", "exit_score", "key_shift_cost", "final_reward")
REWARD = METRICS.index("final_reward")

_tracks: OrderedDict = OrderedDict()


def _track(root: str, tid: str):
    from .store import StoredTrack

    key = (root, tid)
    if key not in _tracks:
        while len(_tracks) >= TRACKS_OPEN:
            _tracks.popitem(last=False)
        _tracks[key] = StoredTrack(Path(root) / "tracks" / tid)
    _tracks.move_to_end(key)
    return _tracks[key]


def evaluate_pair(root: str, a: str, b: str, actions: np.ndarray) -> np.ndarray:
    """Metrics (len(actions), len(METRICS)) of several recipes for one pair; a recipe that
    cannot be rendered gets NaN."""
    from ..rl_dj.optimizer import segment_order
    from ..rl_dj.render import render_window
    from ..rl_dj.reward import evaluate
    from .actions import decode
    from .store import pair_context

    ctx = pair_context(_track(root, a), _track(root, b))
    recipes = [decode(v) for v in actions]
    out = np.full((len(recipes), len(METRICS)), np.nan, dtype=np.float32)
    for k in sorted(range(len(recipes)), key=lambda i: segment_order(recipes[i])):
        try:
            m = evaluate(render_window(recipes[k], ctx), recipes[k], ctx, control=False)
        except (IndexError, ValueError, RuntimeError) as error:
            print(f"pair {a} -> {b}, recipe {k}: {type(error).__name__}: {error}", flush=True)
            continue
        out[k] = [m[name] for name in METRICS]
    return out


def _quiet():
    import warnings

    warnings.filterwarnings("ignore")


class Env:
    """``evaluate([(a, b, actions), ...])`` -> list of metric arrays, in order."""

    def __init__(self, root: Path, workers: int = WORKERS):
        self.root = str(root)
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = "1"  # inherited by the workers: one core each
        self.workers = workers
        self.pool = ProcessPoolExecutor(workers, initializer=_quiet)

    def step_aside(self, log=print) -> None:
        """Between batches: when memory is short, stop the workers until there is enough."""
        if is_low():
            self.pool.shutdown()
            wait_for_memory(log)
            self.pool = ProcessPoolExecutor(self.workers, initializer=_quiet)

    def submit(self, a: str, b: str, actions: np.ndarray):
        return self.pool.submit(evaluate_pair, self.root, a, b, np.asarray(actions))

    def evaluate(self, tasks) -> list[np.ndarray]:
        return [f.result() for f in [self.submit(*t) for t in tasks]]

    def close(self) -> None:
        self.pool.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
