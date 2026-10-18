import numpy as np
import pytest

SR = 22050
LANES = ("vocals", "drums", "bass", "other")


def _tone(freq, n, sr=SR, amp=0.3):
    t = np.arange(n) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


@pytest.fixture
def sr():
    return SR


@pytest.fixture
def synth_lanes():
    """Deterministic 4-second synthetic lanes for A and B."""
    n = SR * 4
    a = {"vocals": _tone(330, n), "drums": _tone(110, n),
         "bass": _tone(60, n), "other": _tone(440, n)}
    b = {"vocals": _tone(392, n), "drums": _tone(120, n),
         "bass": _tone(70, n), "other": _tone(523, n)}
    return a, b
