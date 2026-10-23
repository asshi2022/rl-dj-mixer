import numpy as np
import pytest

from highlights_detector.rl_dj import pitch
from highlights_detector.rl_dj.pitch import (
    find_rubberband, pitch_available, pitch_shift, stretch_to_length,
)

needs_rb = pytest.mark.skipif(not pitch_available(), reason="rubberband not installed")


def _tone(sr=22050, f=440.0, dur=1.0):
    t = np.arange(int(sr * dur)) / sr
    return np.sin(2 * np.pi * f * t).astype(np.float32)


def test_find_rubberband_honours_env(monkeypatch, tmp_path):
    exe = tmp_path / "rubberband.exe"
    exe.write_bytes(b"")
    monkeypatch.setenv("RUBBERBAND_PATH", str(exe))
    assert find_rubberband() == str(exe)


def test_stretch_to_length_exact_search():
    out = stretch_to_length(_tone(), 22050, 26000, "search")
    assert len(out) == 26000
    assert out.dtype == np.float32


@needs_rb
def test_stretch_to_length_exact_final_stereo():
    y = np.stack([_tone(), _tone(f=660.0)], axis=1)
    out = stretch_to_length(y, 22050, 20000, "final")
    assert out.shape == (20000, 2)
    assert out.dtype == np.float32


@needs_rb
def test_pitch_shift_up_one_semitone():
    sr = 22050
    y = _tone(sr)
    out = pitch_shift(y, sr, 1)
    assert len(out) == len(y)
    spec = np.abs(np.fft.rfft(out * np.hanning(len(out))))
    freqs = np.fft.rfftfreq(len(out), 1 / sr)
    assert abs(freqs[np.argmax(spec)] - 440 * 2 ** (1 / 12)) <= 3


def test_pitch_shift_zero_is_identity():
    y = _tone()
    assert pitch_shift(y, 22050, 0) is y
