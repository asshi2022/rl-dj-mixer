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


# --------------------------------------------------------------------------- synthetic tracks
# Shared by the render / reward / search / stitch tests: a TrackAnalysis built directly
# (no Demucs, no beat tracker) whose stems are written as wavs so ``load_lanes`` reads them.

LANE_FREQS = {"vocals": 392.0, "drums": 110.0, "bass": 60.0, "other": 523.0}


def _clicks(beats, n, sr, amp=0.5, length_s=0.01):
    """Short decaying noise bursts on every beat (a click track for alignment tests)."""
    y = np.zeros(n, dtype=np.float32)
    k = int(length_s * sr)
    burst = (amp * np.exp(-np.arange(k) / (k / 5))).astype(np.float32)
    for t in beats:
        i = int(round(t * sr))
        seg = burst[: max(0, min(k, n - i))]
        y[i:i + len(seg)] = seg
    return y


def make_track(tmp_path, name="track", bpm=120.0, n_bars=32, entries=(16,), exits=(16,),
               freqs=None, sr=SR, stereo=False, clicks=False, amp=0.1, duration=None):
    """Write 4 stems + a mix for a constant-tempo 4/4 track and return its TrackAnalysis.

    ``freqs`` overrides per-lane tone frequencies (``None`` -> silent lane);
    ``clicks=True`` makes the drums lane a click on every beat.
    ``stereo=True`` writes the right channel as the left one at half amplitude.
    """
    import soundfile as sf

    from highlights_detector.rl_dj.track_analysis import Cue, TrackAnalysis

    beat_s = 60.0 / bpm
    dur = float(duration) if duration is not None else n_bars * 4 * beat_s
    n = int(round(dur * sr))
    beats = np.arange(0.0, dur - 1e-6, beat_s)
    downbeats = beats[::4].copy()
    freqs = {**LANE_FREQS, **(freqs or {})}
    lanes = {}
    for lane in LANES:
        if lane == "drums" and clicks:
            lanes[lane] = _clicks(beats, n, sr)
        elif freqs[lane] is None:
            lanes[lane] = np.zeros(n, np.float32)
        else:
            lanes[lane] = _tone(freqs[lane], n, sr, amp)
    stem_dir = tmp_path / name / "separated" / "htdemucs" / name
    stem_dir.mkdir(parents=True)

    def _out(y):
        return np.stack([y, 0.5 * y], axis=1) if stereo else y

    for lane, y in lanes.items():
        sf.write(stem_dir / f"{lane}.wav", _out(y), sr, subtype="FLOAT")
    mix_path = tmp_path / name / f"{name}.wav"
    sf.write(mix_path, _out(sum(lanes.values())), sr, subtype="FLOAT")

    nb = len(downbeats)
    zeros = np.zeros(nb)
    return TrackAnalysis(
        path=str(mix_path), stem_dir=str(stem_dir), duration=n / sr, bpm=float(bpm),
        beats=beats, downbeats=downbeats, tonic=0, mode="major", camelot="8B",
        phrase_bars=np.arange(0, nb, 8), bar_loudness_db=zeros - 20.0, bar_vocal=zeros.copy(),
        bar_bass=zeros.copy(), bar_drums=zeros.copy(),
        entries=[Cue(float(downbeats[b]), int(b), 1.0, "drop") for b in entries],
        exits=[Cue(float(downbeats[b]), int(b), 1.0, "phrase") for b in exits],
        main_highlight_bar=int(entries[0]) if entries else 0, grid_backend="fake",
    )


@pytest.fixture
def track_factory(tmp_path):
    """``track_factory(name=..., bpm=..., ...)`` -> TrackAnalysis written under tmp_path."""
    return lambda **kw: make_track(tmp_path, **kw)


def flat_lane(eq=(0.0, 0.0, 0.0), fade=(0.0, 1.0)):
    from highlights_detector.rl_dj.recipe import LaneSetting

    return LaneSetting(eq[0], eq[1], eq[2], fade[0], fade[1])


def make_recipe(exit_choice=0, entry_choice=0, length_bars=4, key_shift=0,
                a=None, b=None):
    """Recipe with the same LaneSetting for every lane (overridable per lane via dicts)."""
    from highlights_detector.rl_dj.recipe import Recipe

    def lanes(spec):
        if spec is None:
            spec = flat_lane()
        if isinstance(spec, dict):
            return {l: spec.get(l, flat_lane()) for l in LANES}
        return {l: spec for l in LANES}

    return Recipe(exit_choice, entry_choice, length_bars, key_shift, lanes(a), lanes(b))
