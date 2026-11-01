import json
from collections import Counter

import pytest

from highlights_detector.web.audio_files import TrackError
from highlights_detector.web.listening import OPPONENTS, ListeningTest

METHODS = ("agent", *OPPONENTS)


@pytest.fixture
def test(tmp_path):
    (tmp_path / "clips").mkdir()
    pairs = [{"id": str(k), "a": f"A{k}", "b": f"B{k}",
              "clips": {m: f"{k}_{m}.mp3" for m in METHODS}} for k in range(6)]
    (tmp_path / "pairs.json").write_text(json.dumps({"pairs": pairs}))
    return ListeningTest(tmp_path)


def test_listener_hears_the_agent_against_rotating_methods(test):
    opponents = Counter()
    for name in ("Ann", "Bo", "Cy"):
        todo = test.start(name)
        assert len(todo) == 6 and "methods" not in todo[0] and "clips" not in todo[0]
        for t in todo:
            names = {test.clip(name, t["pair"], w).stem.split("_", 1)[1]
                     for w in ("first", "second")}
            assert "agent" in names
            opponents.update(names - {"agent"})
    assert set(opponents.values()) == {6}  # 18 comparisons, 6 with each method


def test_votes_are_saved_once_and_the_test_can_be_continued(test):
    todo = test.start("Ann")
    pair = todo[0]["pair"]
    second = test.clip("Ann", pair, "second").stem.split("_", 1)[1]
    test.vote("Ann", pair, "second")
    test.vote("Ann", pair, "first")  # ignored: already answered
    test.vote("Ann", todo[1]["pair"], "same")
    votes = test.votes()
    assert [v["winner"] for v in votes] == [second, ""]
    left = ListeningTest(test.folder).start(" Ann ")
    assert [t["pair"] for t in left] == [t["pair"] for t in todo[2:]]


def test_problems_are_explained(test, tmp_path):
    for call in (lambda: test.start("  "), lambda: test.vote("Nobody", "1", "same"),
                 lambda: ListeningTest(tmp_path / "none").start("Ann")):
        with pytest.raises(TrackError):
            call()
    test.start("Ann")
    with pytest.raises(TrackError):
        test.clip("Ann", "99", "first")
