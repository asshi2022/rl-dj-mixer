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
