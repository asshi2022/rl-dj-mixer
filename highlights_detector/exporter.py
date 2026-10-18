from pathlib import Path

from pydub import AudioSegment

from .models import Candidate


class HighlightExporter:
    """Exports each candidate as a short clip next to the source song."""

    def __init__(self, pre_seconds: float = 1.5, post_seconds: float = 12.0) -> None:
        self._pre_seconds = pre_seconds
        self._post_seconds = post_seconds

    def export(self, song_file: str, candidates: list[Candidate]) -> None:
        source = Path(song_file)
        audio = AudioSegment.from_file(source)

        output_dir = source.parent / "highlights"
        output_dir.mkdir(parents=True, exist_ok=True)

        for idx, candidate in enumerate(candidates, start=1):
            clip = self._clip(audio, candidate.time)
            output = output_dir / f"{idx}.mp3"

            clip.export(output, format="mp3")
            candidate.file = str(output)

    def _clip(self, audio: AudioSegment, time: float) -> AudioSegment:
        start_ms = max(0, int((time - self._pre_seconds) * 1000))
        end_ms = int((time + self._post_seconds) * 1000)
        return audio[start_ms:end_ms]
