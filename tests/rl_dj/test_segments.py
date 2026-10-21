import numpy as np
from highlights_detector.rl_dj.segments import slice_segment


def test_slice_segment_length_and_center():
    sr = 22050
    y = np.arange(sr * 10, dtype=np.float32)
    seg = slice_segment(y, center_s=5.0, pre_s=1.0, post_s=2.0, sr=sr)
    assert len(seg) == int(3.0 * sr)
    assert seg[0] == float(int(4.0 * sr))  # starts 1s before center


def test_slice_segment_clamps_at_start():
    sr = 22050
    y = np.arange(sr * 10, dtype=np.float32)
    seg = slice_segment(y, center_s=0.2, pre_s=1.0, post_s=1.0, sr=sr)
    assert len(seg) == int(2.0 * sr)  # zero-padded on the left
    assert seg[0] == 0.0
