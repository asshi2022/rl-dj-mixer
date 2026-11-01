"""Everything that needs hours, in order; safe to stop and start again.

    python -m highlights_detector.ml.night
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import time
import traceback

from . import compat, dataset, pairs, train_agent
from .store import ML_ROOT


def keep_awake(on: bool) -> None:
    """Windows must not go to sleep while this runs (the screen may turn off)."""
    if sys.platform == "win32":
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tracks", type=int, default=500)
    args = p.parse_args()
    ML_ROOT.mkdir(parents=True, exist_ok=True)

    def log(text: str) -> None:
        line = f"{time.strftime('%d.%m %H:%M:%S')}  {text}"
        print(line, flush=True)
        with open(ML_ROOT / "night.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    keep_awake(True)
    try:
        log("start")
        dataset.build(args.tracks, log=log)
        for split in pairs.COUNTS:
            pairs.collect(split, log=log)
        compat.train(log=log)
        train_agent.train(log=log)
        train_agent.test(log=log)
        log("all done")
    except BaseException as error:
        log(f"stopped: {type(error).__name__}: {error}")
        traceback.print_exc()
        raise
    finally:
        keep_awake(False)


if __name__ == "__main__":
    main()
