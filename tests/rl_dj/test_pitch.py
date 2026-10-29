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


def _rms_db(y):
    return 20.0 * np.log10(float(np.sqrt(np.mean(np.square(y, dtype=np.float64)))))


@needs_rb
@pytest.mark.parametrize("op", ["shift", "stretch"])
def test_hot_input_keeps_its_level(op):
    """Decoded mp3s peak above 1.0; the rubberband CLI clamps at 1 and by default restarts
    with reduced gain. Processing must be scale-invariant: a hot input comes out at the same
    relative level as a quiet one."""
    def run(y):
        if op == "shift":
            return pitch_shift(y, 22050, -1)
        return stretch_to_length(y, 22050, int(len(y) * 1.05), "final")

    x = _tone(dur=2.0)
    mid = slice(4410, -4410)  # skip rubberband's edge ramps
    quiet = _rms_db(run(0.3 * x)[mid]) - _rms_db(0.3 * x[mid])
    hot = run(1.5 * x)
    assert np.max(np.abs(hot)) > 1.2  # not clamped at 1.0
    assert abs((_rms_db(hot[mid]) - _rms_db(1.5 * x[mid])) - quiet) < 0.1


def test_rubberband_failure_reports_stderr(monkeypatch):
    import subprocess

    from highlights_detector.rl_dj import pitch as pitch_mod

    def failing_run(cmd, **kw):
        raise subprocess.CalledProcessError(2, cmd, output=b"", stderr=b"bad option -Z")

    monkeypatch.setattr(pitch_mod, "find_rubberband", lambda: "rubberband")
    monkeypatch.setattr(pitch_mod.subprocess, "run", failing_run)
    with pytest.raises(RuntimeError, match="bad option -Z"):
        pitch_mod.pitch_shift(np.zeros(1000, np.float32), 22050, 1)
