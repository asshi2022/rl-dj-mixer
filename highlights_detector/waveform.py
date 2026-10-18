import librosa
import matplotlib.pyplot as plt
import numpy as np

from .models import Candidate


class WaveformBuilder:
    """Renders the song waveform with highlight markers."""

    COLORS = ("red", "orange", "green", "blue", "purple")

    def build(
        self,
        song_file: str,
        candidates: list[Candidate],
        output_file: str = "waveform.png",
    ) -> str:
        audio, sr = librosa.load(song_file, sr=None)
        timeline = np.linspace(0, len(audio) / sr, len(audio))

        plt.figure(figsize=(14, 4))
        plt.plot(timeline, audio, linewidth=0.3)

        for idx, candidate in enumerate(candidates[: len(self.COLORS)]):
            plt.axvline(
                candidate.time,
                color=self.COLORS[idx],
                linestyle="--",
                linewidth=2,
            )
            plt.text(candidate.time, 0, f"#{idx + 1}")

        plt.tight_layout()
        plt.savefig(output_file)
        plt.close()

        return output_file
