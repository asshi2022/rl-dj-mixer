import pytest

from highlights_detector.separator import DemucsSeparator


def test_stem_dir_reruns_when_bass_missing(tmp_path, monkeypatch):
    song = tmp_path / "song.mp3"
    song.write_bytes(b"")
    stems = tmp_path / "separated" / "htdemucs" / "song"
    stems.mkdir(parents=True)
    for name in ("vocals", "drums", "other"):
        (stems / f"{name}.wav").write_bytes(b"")

    sep = DemucsSeparator()
    calls = []
    monkeypatch.setattr(sep, "_run_demucs", lambda p: calls.append(p))

    with pytest.raises(FileNotFoundError, match=r"bass\.wav"):
        sep.stem_dir(str(song))
    assert len(calls) == 1
