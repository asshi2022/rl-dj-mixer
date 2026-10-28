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
    assert "C major" in ok and "G major" in ok
    assert "+1 semitones" in ok
    assert any(w in ok for w in ("perfect match (distance 0", "compatible (distance 1", "clash (distance"))
    assert "8 bars" in ok
    assert "unavailable" not in ok


def test_tables():
    df = metrics_table({"camelot_score": 1.0, "dip": 0.25})
    assert list(df.columns) == ["Metric", "Value"] and len(df) == 2
    t = top_table(_res())
    assert t.iloc[0]["Exit A"] == "01:01" and t.iloc[0]["Drop B"] == "01:15"
    assert t.iloc[0]["Bars"] == Recipe.random(np.random.default_rng(0), 1, 1).length_bars
    assert t.iloc[0]["Reward"] == 1.5
    assert top_table(_res(), bars=[4]).iloc[0]["Bars"] == 4


def test_tabs_build():
    with gr.Blocks():
        build_stitch_tab()


def _run_setup(monkeypatch, tmp_path, n_top=1, render_ok=True):
    
    res = _res()
    rec = res.recipe
    res.top = [(2.0 - i, rec, {"x": 1.0}) for i in range(n_top)]
    sr = 8000
    res.audio = np.zeros((sr, 2), np.float32)
    res.sr = sr
    res.out_start_s, res.out_landing_s, res.a_exit_s, res.b_landing_s = 0.2, 0.5, 61.0, 75.0
    res.window = object()
    monkeypatch.setattr(stitch_ui, "UI_CACHE", tmp_path / "ui")
    monkeypatch.setattr(stitch_ui, "stitch_tracks", lambda *a, **k: res)
    monkeypatch.setattr(stitch_ui, "_zoom_plot", lambda r: str(tmp_path / "z.png"))

    def fake_render(rec, a, b, span="preview"):
        if not render_ok:
            raise RuntimeError("boom")
        return np.zeros((sr, 2), np.float32), {"length_bars": 4}
    monkeypatch.setattr(stitch_ui, "render_stitch", fake_render)
    return res


def test_run_stitch_outputs(monkeypatch, tmp_path):
    _run_setup(monkeypatch, tmp_path, n_top=2)
    out = stitch_ui.run_stitch("a.mp3", None, "b.mp3", None, 10)
    assert len(out) == 10  # full, overview, info, zoom, top, 3 previews, metrics, recipe
    assert out[5] and out[6] and out[7] is None
    assert out[4].iloc[0]["Bars"] == 4
    assert out[9]["effective_length_bars"] == 8


def test_run_stitch_preview_failure_keeps_full(monkeypatch, tmp_path):
    _run_setup(monkeypatch, tmp_path, render_ok=False)
    out = stitch_ui.run_stitch("a.mp3", None, "b.mp3", None, 10)
    assert out[0] and out[5] is None


def test_run_stitch_errors(monkeypatch, tmp_path):
    _run_setup(monkeypatch, tmp_path)
    with pytest.raises(gr.Error, match="track B"):
        stitch_ui.run_stitch("a.mp3", None, None, None, 10)

    def bad(*a, **k):
        raise ValueError()
    monkeypatch.setattr(stitch_ui, "stitch_tracks", bad)
    with pytest.raises(gr.Error, match="ValueError"):
        stitch_ui.run_stitch("a.mp3", None, "b.mp3", None, 10)


def test_prune_cache(tmp_path):
    import os
    for i in range(20):
        f = tmp_path / f"f{i}.wav"
        f.write_bytes(b"x")
        os.utime(f, (1000 + i, 1000 + i))
    stitch_ui.prune_cache(keep=2, directory=tmp_path)
    left = sorted(f.name for f in tmp_path.iterdir())
    assert len(left) == 2 * stitch_ui.FILES_PER_RUN and "f19.wav" in left and "f0.wav" not in left
