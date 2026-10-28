import gradio as gr
import pandas as pd

from . import build_analyzer
from .config import AnalysisConfig
from .models import Candidate
from .rl_dj.stitch_ui import build_stitch_tab
from .waveform import WaveformBuilder

config = AnalysisConfig()
analyzer = build_analyzer(config)
waveform_builder = WaveformBuilder()


def _to_dataframe(candidates: list[Candidate]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Rank": idx + 1,
            "Time": round(c.time, 2),
            "Score": round(c.score, 3),
            "Bonus": round(c.bonus, 3),
            "Energy": round(c.features.energy_growth, 3),
            "Beat": round(c.features.beat_strength, 3),
            "VocalGap": round(c.features.vocal_gap, 3),
            "VocalEntrance": round(c.features.vocal_entrance, 3),
            "DrumEntrance": round(c.features.drum_entrance, 3),
        }
        for idx, c in enumerate(candidates[: config.top_n])
    ])


def _audio_outputs(candidates: list[Candidate]) -> list[str | None]:
    files = [c.file for c in candidates[: config.top_n]]
    files.extend([None] * (config.top_n - len(files)))
    return files


def process(song_file: str) -> list:
    try:
        candidates = analyzer.analyze(song_file)
    except Exception as error:
        raise gr.Error(f"Analysis failed: {error}")

    waveform = waveform_builder.build(song_file, candidates)
    dataframe = _to_dataframe(candidates)

    return [waveform, dataframe, *_audio_outputs(candidates)]


with gr.Blocks(title="Music Highlight Detector") as demo:
    with gr.Tabs():
        with gr.Tab("🎵 Highlights"):
            gr.Markdown("# 🎵 Music Highlight Detector")

            audio_input = gr.Audio(type="filepath", label="Upload Audio")
            analyze_button = gr.Button("Analyze")

            waveform_output = gr.Image()
            table_output = gr.Dataframe()

            with gr.Row():
                highlight_players = [
                    gr.Audio(label=f"Top {rank}")
                    for rank in range(1, config.top_n + 1)
                ]

            analyze_button.click(
                fn=process,
                inputs=audio_input,
                outputs=[waveform_output, table_output, *highlight_players],
            )

        with gr.Tab("🎚 Stitch"):
            build_stitch_tab()
