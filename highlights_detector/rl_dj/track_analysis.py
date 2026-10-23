"""Cached per-track analysis: grid, key, per-bar profiles, entry/exit cues (spec 2.3-2.4)."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .beatgrid import detect_grid
from .keys import camelot, detect_key
from .recipe import LANES, MAX_ENTRIES, MAX_EXITS

ANALYSIS_VERSION = "1"
SEARCH_SR = 22050
PHRASE_BARS = 8
LEAD_IN_BARS = 4  # an entry needs at least this many bars of B before it
TAIL_BARS = 4  # an exit needs at least this many bars of A after it
MIN_EXIT_BAR = 8
DROP_WINDOW = 4  # local-maximum neighbourhood, in bars
DROP_MIN = 0.1  # raw drop score below this is noise, not a section start
MERGE_BONUS = 0.25
MERGE_CAP = 1.25

_EXTRACTOR = None  # FeatureExtractor loads Silero VAD; keep it across analyses


@dataclass(frozen=True)
class Cue:
    time: float  # seconds, on a downbeat
    bar: int  # index into downbeats
    score: float
    source: str  # "vocal" | "drop" | "vocal+drop" | "fallback"


@dataclass(eq=False)
class TrackAnalysis:
    path: str
    stem_dir: str
    duration: float
    bpm: float
    beats: np.ndarray
    downbeats: np.ndarray
    tonic: int
    mode: str
    camelot: str
    phrase_bars: np.ndarray
    bar_loudness_db: np.ndarray
    bar_vocal: np.ndarray
    bar_bass: np.ndarray
    bar_drums: np.ndarray
    entries: list[Cue] = field(default_factory=list)
    exits: list[Cue] = field(default_factory=list)
    main_highlight_bar: int = 0

    _ARRAYS = ("beats", "downbeats", "bar_loudness_db", "bar_vocal", "bar_bass", "bar_drums")

    @property
    def n_bars(self) -> int:
        return len(self.downbeats)

    def to_json(self) -> dict:
        d = {
            "version": ANALYSIS_VERSION,
            "path": self.path,
            "stem_dir": self.stem_dir,
            "duration": float(self.duration),
            "bpm": float(self.bpm),
            "tonic": int(self.tonic),
            "mode": self.mode,
            "camelot": self.camelot,
            "phrase_bars": [int(b) for b in self.phrase_bars],
            "entries": [asdict(c) for c in self.entries],
            "exits": [asdict(c) for c in self.exits],
            "main_highlight_bar": int(self.main_highlight_bar),
        }
        for name in self._ARRAYS:
            d[name] = np.asarray(getattr(self, name), dtype=float).tolist()
        return d

    @classmethod
    def from_json(cls, d: dict) -> "TrackAnalysis":
        return cls(
            path=d["path"],
            stem_dir=d["stem_dir"],
            duration=float(d["duration"]),
            bpm=float(d["bpm"]),
            tonic=int(d["tonic"]),
            mode=d["mode"],
            camelot=d["camelot"],
            phrase_bars=np.asarray(d["phrase_bars"], dtype=int),
            entries=[Cue(**c) for c in d["entries"]],
            exits=[Cue(**c) for c in d["exits"]],
            main_highlight_bar=int(d["main_highlight_bar"]),
            **{name: np.asarray(d[name], dtype=float) for name in cls._ARRAYS},
        )

    def __eq__(self, other) -> bool:
        if not isinstance(other, TrackAnalysis):
            return NotImplemented
        return self.to_json() == other.to_json()

    __hash__ = None


# --------------------------------------------------------------------------- profiles


def _bar_bounds(downbeats: np.ndarray, duration: float, bpm: float) -> np.ndarray:
    """(n_bars, 2) start/end seconds; bar k = [downbeats[k], downbeats[k+1])."""
    if len(downbeats) >= 2:
        bar_len = float(np.median(np.diff(downbeats)))
    else:
        bar_len = 4 * 60.0 / bpm if bpm > 0 else duration
    ends = np.append(downbeats[1:], min(duration, downbeats[-1] + bar_len))
    return np.stack([downbeats, ends], axis=1)


def _bar_rms(y: np.ndarray, sr: int, bounds: np.ndarray) -> np.ndarray:
    out = np.zeros(len(bounds))
    for k, (t0, t1) in enumerate(bounds):
        seg = y[int(round(t0 * sr)):int(round(t1 * sr))]
        if len(seg):
            out[k] = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
    return out


def _norm_max(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x)) if len(x) else 0.0
    return x / m if m > 0 else np.zeros_like(x)


# --------------------------------------------------------------------------- candidates


def _drop_scores(loud_db: np.ndarray, drums: np.ndarray, bass: np.ndarray) -> np.ndarray:
    """Raw drop score per bar; 0 where there are fewer than 2 bars on either side."""
    n = len(loud_db)
    score = np.zeros(n)
    for i in range(2, n - 1):
        def delta(x):
            return float(np.mean(x[i:i + 2]) - np.mean(x[i - 2:i]))

        d_loud = float(np.clip(delta(loud_db) / 12.0, 0.0, 1.0))
        score[i] = 0.5 * d_loud + 0.25 * delta(drums) + 0.25 * delta(bass)
    return score


def _drop_candidates(raw: np.ndarray) -> dict[int, float]:
    """Local maxima within +-DROP_WINDOW bars above DROP_MIN, normalised by the max."""
    peaks = {}
    for i, s in enumerate(raw):
        if s < DROP_MIN:
            continue
        lo, hi = max(0, i - DROP_WINDOW), min(len(raw), i + DROP_WINDOW + 1)
        window = raw[lo:hi]
        if lo + int(np.argmax(window)) == i:  # first maximum wins on plateaus
            peaks[i] = float(s)
    top = max(peaks.values(), default=0.0)
    return {b: s / top for b, s in peaks.items()} if top > 0 else {}


def _vocal_candidates(vocals, downbeats: np.ndarray) -> dict[int, float]:
    by_bar: dict[int, float] = {}
    for t, s in vocals:
        b = int(np.argmin(np.abs(downbeats - float(t))))
        by_bar[b] = max(by_bar.get(b, -np.inf), float(s))
    top = max(by_bar.values(), default=0.0)
    if top <= 0:
        return {b: 0.0 for b in by_bar}
    return {b: max(0.0, s / top) for b, s in by_bar.items()}


def _merge(vocal: dict[int, float], drop: dict[int, float]) -> dict[int, tuple[float, str]]:
    """Each drop absorbs the nearest unused vocal cue within 1 bar; the cue sits on the drop bar."""
    out: dict[int, tuple[float, str]] = {}
    used = set()
    for b, s in sorted(drop.items(), key=lambda kv: -kv[1]):
        near = [v for v in (b, b - 1, b + 1) if v in vocal and v not in used]
        if near:
            v = near[0]
            used.add(v)
            out[b] = (min(MERGE_CAP, max(s, vocal[v]) + MERGE_BONUS), "vocal+drop")
        else:
            out[b] = (s, "drop")
    for b, s in vocal.items():
        if b not in used and (b not in out or out[b][0] < s):
            out[b] = (s, "vocal")
    return out


def _entries(vocal, drop, loud_db, downbeats) -> list[Cue]:
    n = len(downbeats)
    vocal = {b: s for b, s in vocal.items() if b >= LEAD_IN_BARS}
    drop = {b: s for b, s in drop.items() if b >= LEAD_IN_BARS}
    merged = _merge(vocal, drop)
    ranked = sorted(merged.items(), key=lambda kv: (-kv[1][0], kv[0]))[:MAX_ENTRIES]
    cues = [Cue(float(downbeats[b]), int(b), float(s), src) for b, (s, src) in ranked]
    if not cues:
        first = min(LEAD_IN_BARS, n - 1)
        b = first + int(np.argmax(loud_db[first:]))
        cues = [Cue(float(downbeats[b]), b, 0.0, "fallback")]
    return cues


def _exits(phrase_bars, downbeats, duration, bar_vocal, main_bar) -> list[Cue]:
    n = len(downbeats)
    cues = []
    for b in phrase_bars:
        b = int(b)
        if not MIN_EXIT_BAR <= b <= n - TAIL_BARS:
            continue
        t = float(downbeats[b])
        prescore = (
            0.4 * (t / duration)
            + 0.3 * float(b >= main_bar + PHRASE_BARS)
            + 0.3 * (1.0 - min(bar_vocal[b - 1], bar_vocal[b]))
        )
        cues.append(Cue(t, b, float(prescore), "phrase"))
    cues = sorted(cues, key=lambda c: (-c.score, c.time))[:MAX_EXITS]
    return sorted(cues, key=lambda c: c.time)


# --------------------------------------------------------------------------- vocals


def _default_vocal_fn(path: str, stem_dir) -> list[tuple[float, float]]:
    global _EXTRACTOR
    from highlights_detector.config import AnalysisConfig
    from highlights_detector.feature_extractor import FeatureExtractor
    from highlights_detector.scorer import HighlightScorer

    if _EXTRACTOR is None:
        _EXTRACTOR = FeatureExtractor(AnalysisConfig())
    stem_dir = Path(stem_dir)
    features = _EXTRACTOR.extract(path, str(stem_dir / "vocals.wav"), str(stem_dir / "drums.wav"))
    scorer = HighlightScorer()
    return [(float(f.time), float(scorer.score(f)[0])) for f in features]


# --------------------------------------------------------------------------- cache + entry point


def _cache_file(path: str, cache_dir: str) -> Path:
    st = os.stat(path)
    key = f"{path}|{st.st_size}|{st.st_mtime_ns}"
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return Path(cache_dir) / f"{digest}_v{ANALYSIS_VERSION}.json"


def _read_cache(file: Path):
    try:
        with open(file, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("version") != ANALYSIS_VERSION:
            return None
        return TrackAnalysis.from_json(d)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _write_cache(file: Path, analysis: TrackAnalysis) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(analysis.to_json(), fh)
    os.replace(tmp, file)


def analyze_track(
    path: str,
    *,
    separator=None,
    grid_fn=detect_grid,
    vocal_fn=None,
    cache_dir: str | None = "cache/analysis",
) -> TrackAnalysis:
    import librosa

    path = str(Path(path).resolve())
    cache_file = _cache_file(path, cache_dir) if cache_dir is not None else None
    if cache_file is not None and cache_file.exists():
        cached = _read_cache(cache_file)
        if cached is not None:
            return cached

    if separator is None:
        from highlights_detector.separator import DemucsSeparator

        separator = DemucsSeparator()
    vocal_fn = vocal_fn or _default_vocal_fn

    stem_dir = Path(separator.stem_dir(path))
    sr = SEARCH_SR
    mix, _ = librosa.load(path, sr=sr, mono=True)
    stems = {lane: librosa.load(str(stem_dir / f"{lane}.wav"), sr=sr, mono=True)[0] for lane in LANES}
    duration = len(mix) / sr

    low = _sum(stems["drums"], stems["bass"])
    grid = grid_fn(path, y=mix, sr=sr, low_y=low)
    beats = np.asarray(grid.beats, dtype=float)
    downbeats = np.asarray(grid.downbeats, dtype=float)
    if len(downbeats) < 2:
        downbeats = beats[::4].copy()
    bpm = float(grid.bpm)

    tonic, mode = detect_key(_sum(stems["bass"], stems["other"]), sr)

    bounds = _bar_bounds(downbeats, duration, bpm)
    bar_loudness_db = 20.0 * np.log10(_bar_rms(mix, sr, bounds) + 1e-9)
    bar_vocal = _norm_max(_bar_rms(stems["vocals"], sr, bounds))
    bar_bass = _norm_max(_bar_rms(stems["bass"], sr, bounds))
    bar_drums = _norm_max(_bar_rms(stems["drums"], sr, bounds))

    drop = _drop_candidates(_drop_scores(bar_loudness_db, bar_drums, bar_bass))
    vocal = _vocal_candidates(vocal_fn(path, stem_dir), downbeats)
    entries = _entries(vocal, drop, bar_loudness_db, downbeats)
    main_bar = entries[0].bar
    phrase_bars = np.arange(main_bar % PHRASE_BARS, len(downbeats), PHRASE_BARS, dtype=int)
    exits = _exits(phrase_bars, downbeats, duration, bar_vocal, main_bar)

    analysis = TrackAnalysis(
        path=path,
        stem_dir=str(stem_dir),
        duration=float(duration),
        bpm=bpm,
        beats=beats,
        downbeats=downbeats,
        tonic=int(tonic),
        mode=str(mode),
        camelot=camelot(tonic, mode),
        phrase_bars=phrase_bars,
        bar_loudness_db=bar_loudness_db,
        bar_vocal=bar_vocal,
        bar_bass=bar_bass,
        bar_drums=bar_drums,
        entries=entries,
        exits=exits,
        main_highlight_bar=int(main_bar),
    )
    if cache_file is not None:
        _write_cache(cache_file, analysis)
    return analysis


def _sum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = min(len(a), len(b))
    return a[:n] + b[:n]


# --------------------------------------------------------------------------- span loading


def _span_frames(start_s: float, end_s, native_sr: int, total: int) -> tuple[int, int]:
    start = min(total, max(0, int(round(start_s * native_sr))))
    stop = total if end_s is None else min(total, max(start, int(round(end_s * native_sr))))
    return start, stop


def _shape(y: np.ndarray, native_sr: int, sr: int, mono: bool, n_native: int) -> np.ndarray:
    """y is (n, ch). Return (n,) when mono else (n, 2), resampled to sr with exact length."""
    import librosa

    if mono:
        y = y.mean(axis=1)
    else:
        if y.shape[1] == 1:
            y = np.repeat(y, 2, axis=1)
        y = y[:, :2]
    if native_sr != sr:
        target = int(round(n_native * sr / native_sr))
        y = librosa.resample(y, orig_sr=native_sr, target_sr=sr, axis=0)
        y = librosa.util.fix_length(y, size=target, axis=0)
    return np.ascontiguousarray(y, dtype=np.float32)


def load_lanes(analysis: TrackAnalysis, sr: int, mono: bool, start_s: float = 0.0,
               end_s: float | None = None) -> dict[str, np.ndarray]:
    """Read only [start_s, end_s) of each stem, resampled to sr; stereo is (n, 2)."""
    import soundfile as sf

    out = {}
    for lane in LANES:
        file = Path(analysis.stem_dir) / f"{lane}.wav"
        info = sf.info(str(file))
        start, stop = _span_frames(start_s, end_s, info.samplerate, info.frames)
        y, native_sr = sf.read(str(file), start=start, stop=stop, dtype="float32", always_2d=True)
        out[lane] = _shape(y, native_sr, sr, mono, stop - start)
    return out


def load_mix(analysis: TrackAnalysis, sr: int, mono: bool, start_s: float = 0.0,
             end_s: float | None = None) -> np.ndarray:
    """Read only [start_s, end_s) of the original file, resampled to sr; stereo is (n, 2)."""
    import librosa

    start_s = min(max(0.0, float(start_s)), analysis.duration)
    duration = None if end_s is None else max(0.0, min(float(end_s), analysis.duration) - start_s)
    y, _ = librosa.load(analysis.path, sr=sr, mono=mono, offset=start_s, duration=duration)
    if y.ndim == 1:
        y = y if mono else np.stack([y, y], axis=1)
    else:
        y = y.T[:, :2]
    if duration is not None:
        y = librosa.util.fix_length(y, size=int(round(duration * sr)), axis=0)
    return np.ascontiguousarray(y, dtype=np.float32)
