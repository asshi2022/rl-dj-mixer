import csv
import importlib.util
from pathlib import Path
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location(
    "batch_stitch", Path(__file__).resolve().parent.parent / "scripts" / "batch_stitch.py")
bs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bs)


def test_discover_excludes_highlights(tmp_path):
    for n in ["a.mp3", "b.wav", "1highlight.mp3", "highlight.mp3", "notes.txt"]:
        (tmp_path / n).write_bytes(b"x")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "c.mp3").write_bytes(b"x")
    assert [p.name for p in bs.discover_tracks(tmp_path)] == ["a.mp3", "b.wav"]


def test_select_pairs():
    assert len(bs.select_pairs(["a", "b", "c"], 8)) == 6
    ten = [str(i) for i in range(10)]
    pairs = bs.select_pairs(ten, 8, seed=1)
    assert len(pairs) == 8 and len(set(pairs)) == 8 and all(x != y for x, y in pairs)
    assert pairs == bs.select_pairs(ten, 8, seed=1)


def test_failing_pair_recorded_and_batch_continues(tmp_path):
    def stitch(a, b, n_samples, seed):
        if "bad" in a:
            raise RuntimeError("boom")
        return SimpleNamespace(
            audio=0, sr=44100, recipe=SimpleNamespace(key_shift=1),
            a=SimpleNamespace(bpm=120.0, camelot="8A", grid_backend="x"),
            b=SimpleNamespace(bpm=121.0, camelot="9A", grid_backend="y"),
            beatmatched=True, length_bars=8, a_exit_s=65.0, b_landing_s=10.0,
            out_start_s=60.0, metrics={"final_reward": 1.5})

    written = []
    rows = [bs.run_pair(i, a, b, stitch, {}, 5, 0, tmp_path, False,
                        render_fn=lambda r, a, b, span: (0, {}),
                        write_fn=lambda p, au, sr: written.append(p.name))
            for i, (a, b) in enumerate([("bad.mp3", "b.mp3"), ("a.mp3", "b.mp3")], 1)]
    assert "boom" in rows[0]["error"] and rows[1]["error"] == ""
    assert written == ["02_a__b.mp3", "02_a__b_preview.mp3"]
    bs.write_summary(rows, tmp_path)
    with open(tmp_path / "summary.csv", encoding="utf-8") as f:
        got = list(csv.DictReader(f))
    assert len(got) == 2 and got[1]["final_reward"] == "1.5000" and got[1]["a_exit"] == "1:05"
    assert "FAILED" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def _ok_row(pair, beatmatched, off_ms, p90_ms, beat_alignment="0.9000"):
    return {"pair": pair, "a_path": f"a{pair}.mp3", "b_path": f"b{pair}.mp3", "a_name": "",
            "b_name": "", "bpm_a": "120.00", "bpm_b": "121.00", "camelot_a": "8A",
            "camelot_b": "9A", "grid_a": "x", "grid_b": "y", "beatmatched": beatmatched,
            "length_bars": 8, "key_shift": 0, "a_exit": "1:05", "b_landing": "0:10",
            "out_start": "1:05", "grid_offset_ms": off_ms, "grid_offset_p90_ms": p90_ms,
            "beat_alignment": beat_alignment, "final_reward": "1.0000",
            "error": "", "elapsed_s": "1.0"}


def test_summary_flags_beatmatched_rows_with_large_grid_offsets(tmp_path):
    """Flag = beat-matched and (median offset > 30 ms or p90 > 50 ms); NaN is ignored and
    beat_alignment no longer matters (it is low whenever A's drums leave early)."""
    rows = [_ok_row(1, True, "35.0", "45.0"), _ok_row(2, True, "8.0", "20.0", "0.1000"),
            _ok_row(3, False, "90.0", "200.0"), _ok_row(4, True, "12.0", "61.0"),
            _ok_row(5, True, "nan", "nan", "nan")]
    bs.write_summary(rows, tmp_path)
    with open(tmp_path / "summary.csv", encoding="utf-8") as f:
        got = list(csv.DictReader(f))
    assert [r["flag"] for r in got] == ["CHECK GRID", "", "", "CHECK GRID", ""]
    md = (tmp_path / "summary.md").read_text(encoding="utf-8").splitlines()
    line = {i: next(l for l in md if l.startswith(f"| 0{i} ")) for i in range(1, 6)}
    assert "CHECK GRID" in line[1] and "CHECK GRID" in line[4]
    assert all("CHECK GRID" not in line[i] for i in (2, 3, 5))
    assert "35.0" in line[1]  # the offsets are shown in the table


def test_run_pair_reports_grid_offsets(tmp_path):
    def stitch(a, b, n_samples, seed, span="full"):
        return SimpleNamespace(
            audio=0, sr=44100, recipe=SimpleNamespace(key_shift=0),
            a=SimpleNamespace(bpm=120.0, camelot="8A", grid_backend="x"),
            b=SimpleNamespace(bpm=121.0, camelot="9A", grid_backend="y"),
            beatmatched=True, length_bars=8, a_exit_s=65.0, b_landing_s=10.0,
            out_start_s=20.0, metrics={"final_reward": 1.5},
            markers={"grid_offset_ms": 7.25, "grid_offset_p90_ms": 19.5})

    row = bs.run_pair(1, "a.mp3", "b.mp3", stitch, {}, 5, 0, tmp_path, True,
                      write_fn=lambda p, au, sr: None)
    assert row["error"] == ""
    assert row["grid_offset_ms"] == "7.2" and row["grid_offset_p90_ms"] == "19.5"


def test_previews_only_skips_the_full_render(tmp_path):
    seen, rendered, written = [], [], []

    def stitch(a, b, n_samples, seed, span="full"):
        seen.append(span)
        return SimpleNamespace(
            audio=0, sr=44100, recipe=SimpleNamespace(key_shift=0),
            a=SimpleNamespace(bpm=120.0, camelot="8A", grid_backend="x"),
            b=SimpleNamespace(bpm=121.0, camelot="9A", grid_backend="y"),
            beatmatched=True, length_bars=8, a_exit_s=65.0, b_landing_s=10.0,
            out_start_s=20.0, metrics={"final_reward": 1.5})

    row = bs.run_pair(1, "a.mp3", "b.mp3", stitch, {}, 5, 0, tmp_path, True,
                      render_fn=lambda *a, **k: rendered.append(1) or (0, {}),
                      write_fn=lambda p, au, sr: written.append(p.name))
    assert row["error"] == ""
    assert seen == ["preview"] and rendered == []
    assert written == ["01_a__b_preview.mp3"]
