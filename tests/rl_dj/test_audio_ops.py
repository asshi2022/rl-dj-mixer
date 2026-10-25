import numpy as np
from highlights_detector.rl_dj import audio_ops as ops


def test_fit_length_crops_and_pads():
    y = np.ones(10, dtype=np.float32)
    assert len(ops.fit_length(y, 4)) == 4
    padded = ops.fit_length(y, 15)
    assert len(padded) == 15 and padded[-1] == 0.0
    assert padded.dtype == np.float32


def test_fade_curve_endpoints():
    fin = ops.fade_curve(100, 0.0, 1.0, "in")
    assert fin[0] < 0.05 and fin[-1] > 0.95
    fout = ops.fade_curve(100, 0.0, 1.0, "out")
    assert fout[0] > 0.95 and fout[-1] < 0.05


def test_time_stretch_shortens_when_rate_gt_one():
    y = np.sin(2 * np.pi * 220 * np.arange(22050) / 22050).astype(np.float32)
    out = ops.time_stretch(y, 2.0)
    assert len(out) < len(y)


def test_three_band_eq_high_boost_increases_hf_energy():
    sr = 22050
    y = np.sin(2 * np.pi * 8000 * np.arange(sr) / sr).astype(np.float32)
    boosted = ops.three_band_eq(y, sr, 0.0, 0.0, 12.0)
    assert np.sqrt(np.mean(boosted ** 2)) > np.sqrt(np.mean(y ** 2))
    assert boosted.dtype == np.float32


def test_peak_normalize_bounds():
    y = np.array([2.0, -3.0, 1.0], dtype=np.float32)
    out = ops.peak_normalize(y, 0.9)
    assert np.max(np.abs(out)) <= 0.9 + 1e-6
    assert out.dtype == np.float32


def test_fade_in_reaches_exactly_one():
    env = ops.fade_curve(100, 0.2, 0.6, "in")
    assert env[60] == 1.0 and env[-1] == 1.0 and env[19] == 0.0


def test_fade_out_reaches_exactly_zero():
    env = ops.fade_curve(100, 0.2, 0.6, "out")
    assert env[19] == 1.0 and env[60] == 0.0
    assert np.all(np.diff(env) <= 0)


def test_fade_full_span_reaches_endpoints():
    fin = ops.fade_curve(100, 0.0, 1.0, "in")
    fout = ops.fade_curve(100, 0.0, 1.0, "out")
    assert fin[0] == 0.0 and fin[-1] == 1.0
    assert fout[0] == 1.0 and fout[-1] == 0.0


def test_three_band_eq_stereo_filters_each_channel():
    sr = 22050
    rng = np.random.default_rng(1)
    left = rng.standard_normal(sr).astype(np.float32)
    right = rng.standard_normal(sr).astype(np.float32)
    out = ops.three_band_eq(np.stack([left, right], axis=1), sr, -6.0, 0.0, 3.0)
    assert out.shape == (sr, 2)
    np.testing.assert_allclose(out[:, 0], ops.three_band_eq(left, sr, -6.0, 0.0, 3.0), atol=1e-6)
    np.testing.assert_allclose(out[:, 1], ops.three_band_eq(right, sr, -6.0, 0.0, 3.0), atol=1e-6)
