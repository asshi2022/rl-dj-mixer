import sys
from pathlib import Path

from highlights_detector.ml import memory, night


def _fails_once(flag: str) -> None:
    if not Path(flag).exists():
        Path(flag).write_text("")
        sys.exit(night.AGAIN)


def test_work_that_steps_aside_is_started_again(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(night, "wait_for_memory", lambda log: waits.append(1))
    assert night.supervise(_fails_once, str(tmp_path / "flag"), log=lambda _: None) == 0
    assert len(waits) == 2


def test_waiting_ends_when_memory_returns(monkeypatch):
    free, said = iter([1.0, 1.0, 2.0, 6.0]), []
    monkeypatch.setattr(memory, "free_gb", lambda: next(free))
    monkeypatch.setattr(memory.time, "sleep", lambda _: None)
    memory.wait_for_memory(said.append, enough=5.0)
    assert said == ["memory: 1.0 GB free, waiting for 5 GB", "memory: enough again"]


def test_free_memory_is_plausible():
    assert 0 < memory.free_gb()
