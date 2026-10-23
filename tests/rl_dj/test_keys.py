import numpy as np

from highlights_detector.rl_dj.keys import (
    camelot, camelot_distance, camelot_score, detect_key, shift_camelot,
)

SR = 22050


def _triad(root_pc, minor, dur):
    t = np.arange(int(SR * dur)) / SR
    third = 3 if minor else 4
    out = np.zeros_like(t)
    for off in (0, third, 7):
        f = 261.63 * 2 ** ((root_pc + off) / 12)
        for h, a in ((1, 1.0), (2, 0.5), (3, 0.25)):
            out += a * np.sin(2 * np.pi * f * h * t)
    return out


def _prog(chords, each=2.0):
    return np.concatenate([_triad(r, m, each) for r, m in chords]).astype(np.float32)


def test_detects_c_major_triad_progression():
    y = _prog([(0, False), (5, False), (7, False), (0, False)])
    assert detect_key(y, SR) == (0, "major")


def test_detects_a_minor():
    y = _prog([(9, True), (2, True), (4, False), (9, True)])
    assert detect_key(y, SR) == (9, "minor")


def test_camelot_table():
    assert camelot(0, "major") == "8B"
    assert camelot(9, "minor") == "8A"
    assert camelot(7, "major") == "9B"
    assert camelot(4, "minor") == "9A"


def test_shift_camelot():
    assert shift_camelot("8B", 1) == "3B"
    assert shift_camelot("8B", -1) == "1B"


def test_camelot_distance():
    assert camelot_distance("8A", "8A") == 0
    assert camelot_distance("8A", "9A") == 1
    assert camelot_distance("8A", "8B") == 1
    assert camelot_distance("8A", "10B") == 3
    assert camelot_distance("12A", "1A") == 1


def test_camelot_score():
    assert [camelot_score(d) for d in (0, 1, 2, 3)] == [1.0, 0.8, 0.4, 0.0]
