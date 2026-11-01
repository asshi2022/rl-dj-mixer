"""Blind listening test: which of two transitions between the same songs sounds better.

``pairs.json`` (written by ``highlights_detector.ml.listening``) lists song pairs with one clip
per method. A listener hears every pair once: the agent's transition against one other method,
in an order that the page does not know. The opponents rotate from listener to listener, so
each is compared equally often.
"""
from __future__ import annotations

import csv
import threading
import time
from pathlib import Path

import numpy as np

from .audio_files import TrackError, read_json, write_json

SUBJECT = "agent"
OPPONENTS = ("search", "dj_rules", "crossfade")
VOTE_FIELDS = ("time", "listener", "pair", "first", "second", "answer", "winner")


class ListeningTest:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self._lock = threading.Lock()

    def _pairs(self) -> list[dict]:
        pairs = (read_json(self.folder / "pairs.json") or {}).get("pairs", [])
        if not pairs:
            raise TrackError("The clips are not prepared yet. Run: "
                             "python -m highlights_detector.ml.listening")
        return pairs

    def _listener(self, name: str, create: bool = False) -> int:
        """The listener's number; the same name continues the same test."""
        file = self.folder / "listeners.json"
        with self._lock:
            names = (read_json(file) or {"names": []})["names"]
            if name not in names:
                if not create:
                    raise TrackError("Start the test first.")
                names.append(name)
                write_json(file, {"names": names})
            return names.index(name)

    def _plan(self, number: int) -> list[dict]:
        """This listener's comparisons: the same every time the page is opened."""
        pairs = self._pairs()
        rng = np.random.default_rng(1000 + number)
        plan = []
        for k in rng.permutation(len(pairs)):
            methods = [SUBJECT, OPPONENTS[(int(k) + number) % len(OPPONENTS)]]
            if rng.random() < 0.5:
                methods.reverse()
            plan.append({**pairs[k], "methods": methods})
        return plan

    def votes(self) -> list[dict]:
        file = self.folder / "votes.csv"
        if not file.exists():
            return []
        with open(file, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def start(self, name: str) -> list[dict]:
        """Comparisons this listener has not answered yet, without the methods' names."""
        self._pairs()
        name = " ".join(name.split())[:40]
        if not name:
            raise TrackError("Type a name or a nickname.")
        plan = self._plan(self._listener(name, create=True))
        done = {v["pair"] for v in self.votes() if v["listener"] == name}
        return [{"pair": p["id"], "a": p["a"], "b": p["b"], "number": k + 1, "of": len(plan)}
                for k, p in enumerate(plan) if p["id"] not in done]

    def _find(self, name: str, pair: str) -> dict:
        found = next((p for p in self._plan(self._listener(name)) if p["id"] == pair), None)
        if found is None:
            raise TrackError("There is no such comparison.")
        return found

    def clip(self, name: str, pair: str, which: str) -> Path:
        plan = self._find(name, pair)
        return self.folder / "clips" / plan["clips"][plan["methods"][which == "second"]]

    def vote(self, name: str, pair: str, answer: str) -> None:
        plan = self._find(name, pair)
        first, second = plan["methods"]
        winner = {"first": first, "second": second, "same": ""}[answer]
        if any(v["listener"] == name and v["pair"] == pair for v in self.votes()):
            return  # a double click
        with self._lock:
            file = self.folder / "votes.csv"
            new = not file.exists()
            with open(file, "a", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(VOTE_FIELDS)
                w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), name, pair, first, second,
                            answer, winner])
