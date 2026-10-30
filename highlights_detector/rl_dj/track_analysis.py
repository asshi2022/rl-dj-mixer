"""Cached per-track analysis: grid, key, per-bar profiles, entry/exit cues (spec 2.3-2.4)."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .beatgrid import detect_grid
from .keys import camelot, detect_key
from .recipe import LANES, MAX_ENTRIES, MAX_EXITS

ANALYSIS_VERSION = "6"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = PROJECT_ROOT / "cache"  # cache dirs never depend on the working directory
SEARCH_SR = 22050
PHRASE_BARS = 8
LEAD_IN_BARS = 4  # an entry needs at least this many bars of B before it
TAIL_BARS = 4  # an exit needs at least this many bars of A after it
ENTRY_ZONE = 0.20  # B must land within this fraction of its length
ENTRY_ZONE_SHORT = 0.40  # ... or this, for tracks shorter than SHORT_TRACK_S
EXIT_ZONE = 0.80  # A's transition starts at or after this fraction
EXIT_ZONE_SHORT = 0.60
SHORT_TRACK_S = 120.0
MIN_BARS = 8  # fewer bars than this cannot host a transition
DROP_WINDOW = 4  # local-maximum neighbourhood, in bars
DROP_MIN = 0.1  # raw drop score below this is noise, not a section start
MERGE_BONUS = 0.25
MERGE_CAP = 1.25
REGULAR_MIN_BEATS = 8  # fewer beats than this: keep the tracker's downbeats as they are
SEGMENT_GAP = 4.0  # an IBI above this x median is a break: independent phase segments
PHASE_SWITCH_RUN = 3  # consecutive tracker downbeats that must agree to switch the phase
PHASE_WINDOW = 4  # recent tracker downbeats that set / must still support the active phase

_EXTRACTOR = None  # FeatureExtractor loads Silero VAD; keep it across analyses


@dataclass(frozen=True)
class Cue:
    time: float  # seconds, on a downbeat
    bar: int  # index into downbeats
    score: float
    # entries: "vocal" | "drop" | "vocal+drop" | "fallback"; exits: "phrase" | "zone" | "fallback"
    source: str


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
    grid_backend: str = "unknown"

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
            "grid_backend": self.grid_backend,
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
            grid_backend=str(d["grid_backend"]),
            **{name: np.asarray(d[name], dtype=float) for name in cls._ARRAYS},
        )

    def __eq__(self, other) -> bool:
        if not isinstance(other, TrackAnalysis):
            return NotImplemented
        return self.to_json() == other.to_json()

    __hash__ = None


# --------------------------------------------------------------------------- grid


def regularise_downbeats(beats: np.ndarray, raw_downbeats: np.ndarray) -> np.ndarray:
    """Every 4th beat, on the tracker's *local* downbeat phase (4/4, spec 2.3).

    Beats are counted on a virtual index at the track's tempo: each tracked IBI advances it
    by ``max(1, rint(ibi / median_ibi))``, so a half-rate stretch (beat_this tracking every
    2nd beat) or a missed beat counts the beats that are really there. The beats split
    into independent segments only at breaks (IBI > ``SEGMENT_GAP`` x median). Each tracker
    downbeat has the phase ``v[nearest beat] mod 4``. A segment starts on the first
    majority among its first tracker downbeats (the first phase with two votes once at
    least ``PHASE_WINDOW`` are seen; ties to the phase seen first); walking the downbeats
    in order, the phase switches to ``q`` when

    * ``PHASE_SWITCH_RUN`` consecutive downbeats agree on ``q`` (a missed/extra beat or a
      section change; a stray downbeat or two never moves the bar lines), or
    * none of the last ``PHASE_WINDOW`` downbeats is on the active phase any more and ``q``
      is their majority (a tracker that wobbles between two other phases, e.g. marking
      every 2nd beat of an intro, never keeps the bar lines on a phase it does not mark).

    The new phase starts at the first downbeat of the run / window that is on it; the old
    phase runs up to there. Bar lines are the virtual beats ``p + 4n`` of each stretch,
    each mapped to the first tracked beat at or after it. A switch that would leave a bar
    of 1 virtual beat drops that bar line (the extra beat is absorbed by the bar before).
    Without tracker downbeats a segment is on phase 0. The render only anchors on single
    downbeats; spans are tempo-derived.
    """
    beats = np.asarray(beats, dtype=float)
    raw = np.sort(np.asarray(raw_downbeats, dtype=float))
    if len(beats) < REGULAR_MIN_BEATS:
        return raw
    ibi = np.diff(beats)
    med = float(np.median(ibi))
    cuts = np.flatnonzero(ibi > SEGMENT_GAP * med) + 1
    bounds = [0, *cuts.tolist(), len(beats)]
    nearest = np.array([int(np.argmin(np.abs(beats - t))) for t in raw], dtype=int)
    out: list[int] = []
    for s0, s1 in zip(bounds[:-1], bounds[1:]):
        steps = np.maximum(1, np.rint(ibi[s0:s1 - 1] / med)).astype(int)
        v = np.concatenate([[0], np.cumsum(steps)])  # virtual beat of beats s0..s1-1
        ks = nearest[(nearest >= s0) & (nearest < s1)] - s0
        for line in _segment_bar_lines(v, ks):
            k = int(np.searchsorted(v, line, side="left"))  # first beat at/after the line
            if k < len(v) and (not out or out[-1] != s0 + k):
                out.append(s0 + k)
    return beats[np.asarray(out, dtype=int)].copy()


def _majority(phases) -> int:
    """Most frequent phase; ties go to the one that occurs first."""
    phases = [int(q) for q in phases]
    counts = {q: phases.count(q) for q in phases}
    best = max(counts.values())
    return next(q for q in phases if counts[q] == best)


def _start_phase(phases: list[int]) -> int:
    """The first majority: the prefix of at least PHASE_WINDOW downbeats (or all of them)
    where some phase first has two votes."""
    for w in range(min(PHASE_WINDOW, len(phases)), len(phases) + 1):
        if max(phases[:w].count(q) for q in phases[:w]) >= 2:
            return _majority(phases[:w])
    return _majority(phases)


def _segment_bar_lines(v: np.ndarray, ks: np.ndarray) -> list[int]:
    """Virtual beats of the bar lines of a segment with virtual index ``v``, given the
    (segment-relative) beat indices ``ks`` of the tracker downbeats in it."""
    end = int(v[-1]) + 1
    phases = [int(v[k]) % 4 for k in ks]
    starts = [int(v[k]) for k in ks]
    run, win = PHASE_SWITCH_RUN, PHASE_WINDOW
    if not phases:
        stretches = [(0, 0)]
    else:
        active = _start_phase(phases)
        stretches = [(0, active)]
        for i in range(len(phases)):
            group = None
            if i + 1 >= run and len(set(phases[i + 1 - run:i + 1])) == 1 \
                    and phases[i] != active:
                group = list(range(i + 1 - run, i + 1))
            elif i + 1 >= win and active not in phases[i + 1 - win:i + 1]:
                group = list(range(i + 1 - win, i + 1))
            if group is not None:
                active = _majority([phases[g] for g in group])
                start = next(starts[g] for g in group if phases[g] == active)
                stretches.append((max(start, stretches[-1][0] + 1), active))
    out: list[int] = []
    ends = [start for start, _ in stretches[1:]] + [end]
    for (start, p), stop in zip(stretches, ends):
        lines = list(range(start + (p - start) % 4, stop, 4))
        if out and lines and lines[0] - out[-1] < 2:
            out.pop()  # 1-beat bar: the previous bar absorbs the extra beat
        out.extend(lines)
    return out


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
    """Each drop absorbs every unused vocal cue within 1 bar; the cue sits on the drop bar."""
    out: dict[int, tuple[float, str]] = {}
    used = set()
    for b, s in sorted(drop.items(), key=lambda kv: -kv[1]):
        near = [v for v in (b, b - 1, b + 1) if v in vocal and v not in used]
        if near:
            used.update(near)
            best = max(vocal[v] for v in near)
            out[b] = (min(MERGE_CAP, max(s, best) + MERGE_BONUS), "vocal+drop")
        else:
            out[b] = (s, "drop")
    for b, s in vocal.items():
        if b not in used and (b not in out or out[b][0] < s):
            out[b] = (s, "vocal")
    return out


def entry_limit_s(duration: float) -> float:
    """Latest allowed landing time in B."""
    return float(duration) * (ENTRY_ZONE_SHORT if duration < SHORT_TRACK_S else ENTRY_ZONE)


def exit_limit_s(duration: float) -> float:
    """Earliest allowed transition start in A."""
    return float(duration) * (EXIT_ZONE_SHORT if duration < SHORT_TRACK_S else EXIT_ZONE)


def _entries(vocal, drop, loud_db, downbeats, duration, raw_drop) -> list[Cue]:
    n = len(downbeats)
    limit = entry_limit_s(duration) + 1e-9

    def ok(b):
        return b >= LEAD_IN_BARS and float(downbeats[b]) <= limit

    vocal = {b: s for b, s in vocal.items() if ok(b)}
    drop = {b: s for b, s in drop.items() if ok(b)}
    merged = {b: v for b, v in _merge(vocal, drop).items() if ok(b)}
    ranked = sorted(merged.items(), key=lambda kv: (-kv[1][0], kv[0]))[:MAX_ENTRIES]
    cues = [Cue(float(downbeats[b]), int(b), float(s), src) for b, (s, src) in ranked]
    if not cues:
        first = min(LEAD_IN_BARS, n - 1)
        zone = [b for b in range(first, n) if ok(b)]
        if zone:
            b = max(zone, key=lambda k: (float(raw_drop[k]), float(loud_db[k]), -k))
        else:  # empty zone: LEAD_IN_BARS may lie past the limit, by design
            b = first
        cues = [Cue(float(downbeats[b]), b, 0.0, "fallback")]
    return cues


def _exits(phrase_bars, downbeats, duration, bar_vocal) -> list[Cue]:
    """Phrase bars in A's exit zone, prescored by lateness and by not cutting a vocal.
    (No "after the main highlight" term: the main highlight is the top entry cue, which
    lies in the first 20-40 % of the track, so every exit-zone bar is already after it.)"""
    n = len(downbeats)
    limit = exit_limit_s(duration) - 1e-9

    def ok(b):
        return LEAD_IN_BARS <= b <= n - TAIL_BARS and float(downbeats[b]) >= limit

    cues = []
    for b in phrase_bars:
        b = int(b)
        if not ok(b):
            continue
        t = float(downbeats[b])
        prescore = 0.55 * (t / duration) + 0.45 * (1.0 - min(bar_vocal[b - 1], bar_vocal[b]))
        cues.append(Cue(t, b, float(prescore), "phrase"))
    if not cues:  # no phrase bar in the zone: any downbeat bar there, quietest vocals first
        for b in range(n):
            if ok(b):
                score = 1.0 - min(bar_vocal[b - 1], bar_vocal[b])
                cues.append(Cue(float(downbeats[b]), b, float(score), "zone"))
    if not cues:  # nothing fits at all, keep one exit anyway
        b = max(LEAD_IN_BARS, n - PHRASE_BARS)
        return [Cue(float(downbeats[b]), b, 0.0, "fallback")]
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
    fd, tmp = tempfile.mkstemp(prefix=file.stem + ".", suffix=".tmp", dir=file.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(analysis.to_json(), fh)
        os.replace(tmp, file)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def analyze_track(
    path: str,
    *,
    separator=None,
    grid_fn=detect_grid,
    vocal_fn=None,
    cache_dir: str | None = str(CACHE_ROOT / "analysis"),
) -> TrackAnalysis:
    import librosa

    path = str(Path(path).resolve())

    def _separator():
        if separator is not None:
            return separator
        from highlights_detector.separator import DemucsSeparator

        return DemucsSeparator()

    cache_file = _cache_file(path, cache_dir) if cache_dir is not None else None
    if cache_file is not None and cache_file.exists():
        cached = _read_cache(cache_file)
        if cached is not None:
            if not all((Path(cached.stem_dir) / f"{lane}.wav").exists() for lane in LANES):
                # stems deleted since: re-separate, the analysis itself is still valid
                cached.stem_dir = str(_separator().stem_dir(path))
            return cached

    separator = _separator()
    vocal_fn = vocal_fn or _default_vocal_fn

    stem_dir = Path(separator.stem_dir(path))
    sr = SEARCH_SR
    mix, _ = librosa.load(path, sr=sr, mono=True)
    stems = {lane: librosa.load(str(stem_dir / f"{lane}.wav"), sr=sr, mono=True)[0] for lane in LANES}
    duration = len(mix) / sr

    low = _sum(stems["drums"], stems["bass"])
    grid = grid_fn(path, y=mix, sr=sr, low_y=low)
    beats = np.asarray(grid.beats, dtype=float)
    downbeats = regularise_downbeats(beats, np.asarray(grid.downbeats, dtype=float))
    if len(downbeats) < 2:
        downbeats = beats[::4].copy()
    if len(downbeats) < MIN_BARS:
        raise ValueError("track too short for a transition")
    bpm = float(grid.bpm)

    tonic, mode = detect_key(_sum(stems["bass"], stems["other"]), sr)

    bounds = _bar_bounds(downbeats, duration, bpm)
    bar_loudness_db = 20.0 * np.log10(_bar_rms(mix, sr, bounds) + 1e-9)
    bar_vocal = _norm_max(_bar_rms(stems["vocals"], sr, bounds))
    bar_bass = _norm_max(_bar_rms(stems["bass"], sr, bounds))
    bar_drums = _norm_max(_bar_rms(stems["drums"], sr, bounds))

    raw_drop = _drop_scores(bar_loudness_db, bar_drums, bar_bass)
    drop = _drop_candidates(raw_drop)
    vocal = _vocal_candidates(vocal_fn(path, stem_dir), downbeats)
    entries = _entries(vocal, drop, bar_loudness_db, downbeats, duration, raw_drop)
    main_bar = entries[0].bar
    phrase_bars = np.arange(main_bar % PHRASE_BARS, len(downbeats), PHRASE_BARS, dtype=int)
    exits = _exits(phrase_bars, downbeats, duration, bar_vocal)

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
        grid_backend=str(getattr(grid, "backend", "unknown")),
    )
    if cache_file is not None:
        _write_cache(cache_file, analysis)
    return analysis


def _sum(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = min(len(a), len(b))
    return a[:n] + b[:n]


# --------------------------------------------------------------------------- span loading


def _span(analysis: TrackAnalysis, start_s: float, end_s) -> tuple[float, float]:
    """Clamp [start_s, end_s) to [0, duration]; end_s=None means the end of the track."""
    dur = float(analysis.duration)
    start = min(max(0.0, float(start_s)), dur)
    end = dur if end_s is None else min(max(0.0, float(end_s)), dur)
    return start, end


def _span_len(start: float, end: float, sr: int) -> int:
    """The one length rule shared by load_lanes and load_mix."""
    return max(0, int(round(end * sr)) - int(round(start * sr)))


def _empty(mono: bool) -> np.ndarray:
    return np.zeros((0,) if mono else (0, 2), dtype=np.float32)


def _channels(y: np.ndarray, mono: bool) -> np.ndarray:
    """y is (n, ch) -> (n,) when mono else (n, 2)."""
    if mono:
        return y.mean(axis=1)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    return y[:, :2]


def _finish(y: np.ndarray, n: int) -> np.ndarray:
    import librosa

    y = librosa.util.fix_length(y, size=n, axis=0)
    return np.ascontiguousarray(y, dtype=np.float32)


def load_lanes(analysis: TrackAnalysis, sr: int, mono: bool, start_s: float = 0.0,
               end_s: float | None = None) -> dict[str, np.ndarray]:
    """Read only [start_s, end_s) of each stem, resampled to sr; stereo is (n, 2).

    Length is ``round(end_s*sr) - round(start_s*sr)``, identical to ``load_mix``.
    """
    import librosa
    import soundfile as sf

    start_s, end_s = _span(analysis, start_s, end_s)
    n = _span_len(start_s, end_s, sr)
    if n == 0:
        return {lane: _empty(mono) for lane in LANES}
    out = {}
    for lane in LANES:
        file = str(Path(analysis.stem_dir) / f"{lane}.wav")
        info = sf.info(file)
        native = info.samplerate
        start = min(info.frames, int(round(start_s * native)))
        stop = min(info.frames, max(start, int(round(end_s * native))))
        y, _ = sf.read(file, start=start, stop=stop, dtype="float32", always_2d=True)
        y = _channels(y, mono)
        if native != sr and len(y):
            y = librosa.resample(y, orig_sr=native, target_sr=sr, axis=0)
        out[lane] = _finish(y, n)
    return out


def load_mix(analysis: TrackAnalysis, sr: int, mono: bool, start_s: float = 0.0,
             end_s: float | None = None) -> np.ndarray:
    """Read only [start_s, end_s) of the original file, resampled to sr; stereo is (n, 2).

    Length is ``round(end_s*sr) - round(start_s*sr)``, identical to ``load_lanes``.
    """
    import librosa

    start_s, end_s = _span(analysis, start_s, end_s)
    n = _span_len(start_s, end_s, sr)
    if n == 0:
        return _empty(mono)
    y, _ = librosa.load(analysis.path, sr=sr, mono=mono, offset=start_s, duration=end_s - start_s)
    y = y[:, None] if y.ndim == 1 else y.T
    return _finish(_channels(y, mono), n)
