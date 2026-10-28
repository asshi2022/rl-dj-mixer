from types import SimpleNamespace

import gradio as gr
import numpy as np
import pytest

from highlights_detector.rl_dj import stitch_ui
from highlights_detector.rl_dj.recipe import Recipe
from highlights_detector.rl_dj.stitch_ui import (
    build_stitch_tab, info_pills, list_library, metrics_table, pick_path, top_table,
)


def _res(**kw):
    a = SimpleNamespace(bpm=120.0, tonic=0, mode="major", camelot="8B",
                        exits=[SimpleNamespace(time=61.0, bar=30)])
    b = SimpleNamespace(bpm=122.0, tonic=7, mode="major", camelot="9B",
                        entries=[SimpleNamespace(time=75.2, bar=36)])
    rec = Recipe.random(np.random.default_rng(0), 1, 1, allow_shift=False)
    d = dict(a=a, b=b, recipe=rec, length_bars=8, beatmatched=True, pitch_enabled=True,
             markers={"key_shift": 1}, top=[(1.5, rec, {"x": 1.0})], metrics={"x": 1.0})
    d.update(kw)
    return SimpleNamespace(**d)


def test_pick_path_upload_wins():
    assert pick_path("a.mp3", "up.mp3") == "up.mp3"
    assert pick_path("a.mp3", None) == "a.mp3"


def test_pick_path_requires_input():
    with pytest.raises(gr.Error):
        pick_path(None, None)
    with pytest.raises(gr.Error):
        pick_path("", "")


def test_list_library_uses_manifest_labels(tmp_path):
    tracks = tmp_path / "tracks"
    tracks.mkdir()
    (tracks / "042377.mp3").write_bytes(b"x")
    (tracks / "notes.txt").write_bytes(b"x")
    (tmp_path / "manifest.csv").write_text(
        "track_id,genre_top,artist,title\n42377,Electronic,Broke For Free,Night Owl\n",
        encoding="utf-8")
    items = list_library(dirs=(str(tracks),), manifest=str(tmp_path / "manifest.csv"))
    assert items == [("Broke For Free – Night Owl", str(tracks / "042377.mp3"))]


def test_info_pills_mentions_fallback():
    txt = info_pills(_res(beatmatched=False, pitch_enabled=False))
    assert "short blend (tempos too far apart)" in txt
    assert "pitch shift unavailable" in txt
    ok = info_pills(_res())
    assert "beat-matched" in ok and "8B" in ok and "9B" in ok
    assert "unavailable" not in ok


def test_tables():
    df = metrics_table({"camelot_score": 1.0, "dip": 0.25})
    assert list(df.columns) == ["Metric", "Value"] and len(df) == 2
    t = top_table(_res())
    assert t.iloc[0]["Exit A"] == "01:01" and t.iloc[0]["Drop B"] == "01:15"


def test_tabs_build():
    with gr.Blocks():
        build_stitch_tab()
