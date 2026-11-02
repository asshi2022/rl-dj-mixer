"""Everything that needs hours, in order; safe to stop and start again.

    python -m highlights_detector.ml.night

The work runs in a child process. When the computer is short of memory the child ends, and a
new one continues from the saved state once there is enough.
"""
from __future__ import annotations

import argparse
import ctypes
import multiprocessing
import sys
import time
import traceback
from pathlib import Path

from .memory import LowMemory, wait_for_memory

ML_ROOT = Path(__file__).resolve().parents[2] / "data" / "ml"  # store.ML_ROOT without its imports
AGAIN = 75  # the child's exit code for "start me again when there is memory"


def keep_awake(on: bool) -> None:
    """Windows must not go to sleep while this runs (the screen may turn off)."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def log(text: str) -> None:
    line = f"{time.strftime('%d.%m %H:%M:%S')}  {text}"
    print(line, flush=True)
    with open(ML_ROOT / "night.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def work(tracks: int) -> None:
    # imported here: the waiting parent must stay small
    from . import compat, dataset, pairs, train_agent

    try:
        log("start")
        dataset.build(tracks, log=log)
        for split in pairs.COUNTS:
            pairs.collect(split, log=log)
        compat.train(log=log)
        train_agent.train(log=log)
        train_agent.test(log=log)
        log("all done")
    except (LowMemory, MemoryError) as error:
        log(f"memory: stepping aside, {error}")
        sys.exit(AGAIN)
    except BaseException as error:
        log(f"stopped: {type(error).__name__}: {error}")
        traceback.print_exc()
        raise


def supervise(target, *args, log=log) -> int:
    """Run ``target`` in a child process, again and again while it asks for more memory."""
    while True:
        wait_for_memory(log)
        child = multiprocessing.get_context("spawn").Process(target=target, args=args)
        child.start()
        child.join()
        if child.exitcode != AGAIN:
            return child.exitcode


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", type=int, default=500)
    args = p.parse_args()
    ML_ROOT.mkdir(parents=True, exist_ok=True)
    keep_awake(True)
    try:
        sys.exit(supervise(work, args.tracks))
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()
