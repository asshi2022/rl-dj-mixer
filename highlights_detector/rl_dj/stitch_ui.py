"""Gradio "Stitch" tab: studio layout (player, overview, info, zoom, top-3, metrics, recipe)."""
from __future__ import annotations

import copy
import csv
import time
import traceback
from dataclasses import replace
from pathlib import Path

import gradio as gr
import pandas as pd
import soundfile as sf

from .keys import camelot_distance, shift_camelot
from .render import window_length
from .stitch import render_stitch, stitch_tracks
from .track_analysis import CACHE_ROOT
from .transition_waveform import StitchOverviewBuilder, TransitionWaveformBuilder, _mmss

AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
DEFAULT_DIRS = (".", "library", "data/fma/tracks")
FMA_MANIFEST = "data/fma/manifest.csv"
UI_CACHE = CACHE_ROOT / "ui"
N_PREVIEWS = 3
STITCH_PROGRESS = 0.9  # stitch_tracks' 0..1 maps to 0..0.9; previews fill 0.9..0.99
PREVIEW_PROGRESS = 0.99
FILES_PER_RUN = 6
KEEP_RUNS = 10  # cache/ui keeps the files of the newest runs only
PITCH_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _manifest_labels(manifest: str) -> dict[str, str]:
    labels: dict[str, str] = {}
    p = Path(manifest)
    if not p.is_file():
        return labels
    try:
        with open(p, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                tid = str(row.get("track_id", "")).strip()
                if tid:
                    labels[tid.zfill(6)] = f"{row.get('artist', '')} – {row.get('title', '')}"
    except (OSError, csv.Error):
        pass
    return labels


def list_library(dirs=DEFAULT_DIRS, manifest: str = FMA_MANIFEST) -> list[tuple[str, str]]:
    """(label, path) of audio files in `dirs`; FMA files get "Artist – Title" labels."""
    labels = _manifest_labels(manifest)
    items = []
    for d in dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        for f in sorted(p.iterdir()):
            if f.is_file() and f.suffix.lower() in AUDIO_EXT:
                items.append((labels.get(f.stem.zfill(6), f.name), str(f)))
    return items


def pick_path(dropdown: str | None, upload: str | None, which: str = "A") -> str:
    """The uploaded file wins over the dropdown choice."""
    path = upload or dropdown
    if not path:
        raise gr.Error(f"Pick or upload track {which}")
    return path


def key_name(t) -> str:
    return f"{PITCH_NAMES[int(t.tonic) % 12]} {t.mode}"


def info_pills(result) -> str:
    a, b = result.a, result.b
    shift = int(result.markers.get("key_shift", result.recipe.key_shift))
    dist = camelot_distance(a.camelot, shift_camelot(b.camelot, shift))
    compat = {0: "perfect match", 1: "compatible"}.get(dist, "clash")
    lines = [
        f"**A:** {a.bpm:.1f} BPM · {key_name(a)} ({a.camelot})",
        f"**B:** {b.bpm:.1f} BPM · {key_name(b)} ({b.camelot})",
        f"**Camelot compatibility:** {compat} (distance {dist} after shift)",
        f"**Key shift applied to B:** {shift:+d} semitones",
        f"**Transition length:** {result.length_bars} bars",
        "**Tempo:** beat-matched" if result.beatmatched
        else "**Tempo:** short blend (tempos too far apart)",
    ]
    if not result.pitch_enabled:
        lines.append("**Note:** pitch shift unavailable (rubberband not found)")
    return "\n\n".join(lines)


def metrics_table(metrics: dict) -> pd.DataFrame:
    return pd.DataFrame([{"Metric": k, "Value": round(float(v), 3)} for k, v in metrics.items()],
                        columns=["Metric", "Value"])


def top_table(result, bars=None) -> pd.DataFrame:
    """``bars``: effective L of each rendered preview (None where it failed); missing values
    are the L that render_window uses for that recipe, never the raw recipe L."""
    rows = []
    for i, (reward, rec, _m) in enumerate(result.top[:N_PREVIEWS], start=1):
        known = bars[i - 1] if bars and i <= len(bars) else None
        rows.append({
            "Rank": i,
            "Exit A": _mmss(result.a.exits[rec.exit_choice].time),
            "Drop B": _mmss(result.b.entries[rec.entry_choice].time),
            "Bars": known if known else window_length(rec, result.a, result.b),
            "Reward": round(float(reward), 3),
        })
    return pd.DataFrame(rows, columns=["Rank", "Exit A", "Drop B", "Bars", "Reward"])


def prune_cache(keep: int = KEEP_RUNS, directory: Path | None = None) -> None:
    """Delete all but the `keep` newest runs' files (a run = one stitch click, ~6 files)."""
    d = UI_CACHE if directory is None else directory
    if not d.is_dir():
        return
    files = sorted((f for f in d.iterdir() if f.is_file()), key=lambda f: f.stat().st_mtime,
                   reverse=True)
    for f in files[keep * FILES_PER_RUN:]:
        try:
            f.unlink()
        except OSError:
            pass


def _write_wav(audio, sr: int, stem: str) -> str:
    path = UI_CACHE / f"{stem}_{time.time_ns()}.wav"
    sf.write(str(path), audio, sr)
    return str(path)


def _zoom_plot(result) -> str:
    """The search-rate window only (no post-roll), titled with the effective L."""
    win = copy.copy(result.window)
    wn = win.window_n
    win.mix = win.mix[:wn]
    win.a_lanes = {k: y[:wn] for k, y in win.a_lanes.items()}
    win.b_lanes = {k: y[:wn] for k, y in win.b_lanes.items()}
    recipe = replace(result.recipe, length_bars=win.length_bars)
    out = str(UI_CACHE / f"zoom_{time.time_ns()}.png")
    return TransitionWaveformBuilder().build(win, recipe, result.b.bpm, out)


def run_stitch(dd_a, up_a, dd_b, up_b, n_samples, progress=gr.Progress()):
    path_a, path_b = pick_path(dd_a, up_a, "A"), pick_path(dd_b, up_b, "B")
    try:
        UI_CACHE.mkdir(parents=True, exist_ok=True)
        prune_cache()
        def stitch_progress(f, t):  # "Done" only once the previews/plots exist too
            progress(STITCH_PROGRESS * f, desc=t if f < 1.0 else "Rendering previews")

        res = stitch_tracks(path_a, path_b, n_samples=int(n_samples), progress=stitch_progress)
        full = _write_wav(res.audio, res.sr, "stitch")
        overview = StitchOverviewBuilder().build(
            res, str(UI_CACHE / f"overview_{time.time_ns()}.png"))
        zoom = _zoom_plot(res)
        previews, bars = [], []
        top = res.top[:N_PREVIEWS]
        for k, (_reward, rec, _m) in enumerate(top, start=1):
            try:  # one bad preview must not discard the full stitch
                audio, mk = render_stitch(rec, res.a, res.b, span="preview")
                previews.append(_write_wav(audio, res.sr, "preview"))
                bars.append(int(mk["length_bars"]))
            except Exception:
                traceback.print_exc()
                previews.append(None)
                bars.append(None)
            frac = STITCH_PROGRESS + (PREVIEW_PROGRESS - STITCH_PROGRESS) * k / len(top)
            progress(frac, desc="Rendering previews")
        previews += [None] * (N_PREVIEWS - len(previews))
        recipe = {**res.recipe.to_dict(), "effective_length_bars": res.length_bars}
        progress(1.0, desc="Done")
        return [full, overview, info_pills(res), zoom, top_table(res, bars), *previews,
                metrics_table(res.metrics), recipe]
    except gr.Error:
        raise
    except Exception as error:  # readable message, never a traceback in the UI
        traceback.print_exc()
        raise gr.Error(f"Stitch failed: {str(error) or type(error).__name__}")


def build_stitch_tab() -> None:
    """Build the tab's components; call inside a `gr.Blocks` (and a `gr.Tab`)."""
    library = list_library()
    refresh = gr.Button("↻", size="sm", scale=0, min_width=40)
    gr.Markdown("# \U0001f39a Stitch two tracks")
    with gr.Row():
        with gr.Column():
            dd_a = gr.Dropdown(library, label="Track A (from library)", value=None)
            up_a = gr.Audio(type="filepath", sources=["upload"], label="...or upload track A")
        with gr.Column():
            dd_b = gr.Dropdown(library, label="Track B (from library)", value=None)
            up_b = gr.Audio(type="filepath", sources=["upload"], label="...or upload track B")
    n_samples = gr.Slider(10, 400, value=120, step=10,
                          label="Search samples (more = slower, usually better)")
    button = gr.Button("Stitch", variant="primary")

    full = gr.Audio(label="Full stitch", type="filepath", interactive=False)
    overview = gr.Image(label="Overview (A red to B blue)")
    info = gr.Markdown()
    zoom = gr.Image(label="Transition zoom")
    top = gr.Dataframe(label="Top alternatives")
    with gr.Row():
        previews = [gr.Audio(label=f"Alternative {i}", type="filepath", interactive=False)
                    for i in range(1, N_PREVIEWS + 1)]
    metrics = gr.Dataframe(label="Reward metrics")
    with gr.Accordion("Recipe", open=False):
        recipe = gr.JSON()

    def _rescan():
        items = list_library()
        return gr.update(choices=items), gr.update(choices=items)

    refresh.click(_rescan, outputs=[dd_a, dd_b])
    button.click(
        run_stitch, inputs=[dd_a, up_a, dd_b, up_b, n_samples],
        outputs=[full, overview, info, zoom, top, *previews, metrics, recipe],
    )
