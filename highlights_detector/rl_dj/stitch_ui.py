"""Gradio "Stitch" tab: studio layout (player, overview, info, zoom, top-3, metrics, recipe)."""
from __future__ import annotations

import copy
import csv
import time
from pathlib import Path

import gradio as gr
import pandas as pd
import soundfile as sf

from .keys import camelot_distance, shift_camelot
from .stitch import render_stitch, stitch_tracks
from .transition_waveform import StitchOverviewBuilder, TransitionWaveformBuilder, _mmss

AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}
DEFAULT_DIRS = (".", "library", "data/fma/tracks")
FMA_MANIFEST = "data/fma/manifest.csv"
UI_CACHE = Path("cache") / "ui"
N_PREVIEWS = 3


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


def info_pills(result) -> str:
    a, b = result.a, result.b
    shift = int(result.markers.get("key_shift", result.recipe.key_shift))
    dist = camelot_distance(a.camelot, shift_camelot(b.camelot, shift))
    compat = {0: "perfect match", 1: "compatible"}.get(dist, "clash")
    lines = [
        f"**A:** {a.bpm:.1f} BPM · {a.mode} · Camelot {a.camelot}",
        f"**B:** {b.bpm:.1f} BPM · {b.mode} · Camelot {b.camelot}",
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


def top_table(result) -> pd.DataFrame:
    rows = []
    for i, (reward, rec, _m) in enumerate(result.top[:N_PREVIEWS], start=1):
        rows.append({
            "Rank": i,
            "Exit A": _mmss(result.a.exits[rec.exit_choice].time),
            "Drop B": _mmss(result.b.entries[rec.entry_choice].time),
            "Bars": rec.length_bars,
            "Reward": round(float(reward), 3),
        })
    return pd.DataFrame(rows, columns=["Rank", "Exit A", "Drop B", "Bars", "Reward"])


def _write_wav(audio, sr: int, stem: str) -> str:
    UI_CACHE.mkdir(parents=True, exist_ok=True)
    path = UI_CACHE / f"{stem}_{time.time_ns()}.wav"
    sf.write(str(path), audio, sr)
    return str(path)


def _zoom_plot(result) -> str:
    win = copy.copy(result.window)
    win.mix = win.mix[: win.window_n]
    UI_CACHE.mkdir(parents=True, exist_ok=True)
    out = str(UI_CACHE / f"zoom_{time.time_ns()}.png")
    return TransitionWaveformBuilder().build(win, result.recipe, result.b.bpm, out)


def run_stitch(dd_a, up_a, dd_b, up_b, n_samples, progress=gr.Progress()):
    path_a, path_b = pick_path(dd_a, up_a, "A"), pick_path(dd_b, up_b, "B")
    try:
        res = stitch_tracks(path_a, path_b, n_samples=int(n_samples),
                            progress=lambda f, t: progress(f, desc=t))
        full = _write_wav(res.audio, res.sr, "stitch")
        UI_CACHE.mkdir(parents=True, exist_ok=True)
        overview = StitchOverviewBuilder().build(
            res, str(UI_CACHE / f"overview_{time.time_ns()}.png"))
        zoom = _zoom_plot(res)
        previews = []
        for _reward, rec, _m in res.top[:N_PREVIEWS]:
            audio, _mk = render_stitch(rec, res.a, res.b, span="preview")
            previews.append(_write_wav(audio, res.sr, "preview"))
        previews += [None] * (N_PREVIEWS - len(previews))
        return [full, overview, info_pills(res), zoom, top_table(res), *previews,
                metrics_table(res.metrics), res.recipe.to_dict()]
    except gr.Error:
        raise
    except Exception as error:  # readable message, never a traceback in the UI
        raise gr.Error(f"Stitch failed: {error}")


def build_stitch_tab() -> None:
    """Build the tab's components; call inside a `gr.Blocks` (and a `gr.Tab`)."""
    library = list_library()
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

    button.click(
        run_stitch, inputs=[dd_a, up_a, dd_b, up_b, n_samples],
        outputs=[full, overview, info, zoom, top, *previews, metrics, recipe],
    )
