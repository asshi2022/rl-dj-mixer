import subprocess
import sys

import numpy as np

CODE = """
import sys, numpy as np, librosa
sr = 22050
t = np.arange(3 * sr) / sr
ys = [np.sin(2 * np.pi * f * t).astype(np.float32) for f in (220.0, 226.0, 311.1, 220.0)]
if sys.argv[1] == "fast":
    from highlights_detector.rl_dj import fast_librosa
    fast_librosa.install(); fast_librosa.install()
    from librosa.core import constantq
    assert getattr(vars(constantq)["__vqt_filter_fft"], "cached", False)
out = [librosa.feature.chroma_cqt(y=y, sr=sr) for y in ys for _ in range(2)]
out += [librosa.feature.melspectrogram(y=y, sr=sr) for y in ys]
np.savez(sys.argv[2], *out)
"""


def test_cached_filters_give_the_same_numbers(tmp_path):
    for mode in ("plain", "fast"):  # separate processes: install() patches librosa globally
        subprocess.run([sys.executable, "-c", CODE, mode, str(tmp_path / f"{mode}.npz")], check=True)
    plain, fast = np.load(tmp_path / "plain.npz"), np.load(tmp_path / "fast.npz")
    assert len(plain.files) == 12
    for name in plain.files:
        np.testing.assert_array_equal(plain[name], fast[name])
