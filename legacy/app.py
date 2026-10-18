import gradio as gr
import pandas as pd
import librosa
import matplotlib.pyplot as plt
import numpy as np

from analyzer import analyze_song

from rl_dj.transition_builder import (
    build_transition_candidates
)


def build_waveform(song_file, candidates):

    y, sr = librosa.load(song_file, sr=None)

    t = np.linspace(
        0,
        len(y) / sr,
        len(y)
    )

    plt.figure(figsize=(14, 4))

    plt.plot(
        t,
        y,
        linewidth=0.3
    )

    colors = [
        "red",
        "orange",
        "green",
        "blue",
        "purple"
    ]

    for idx, c in enumerate(candidates[:5]):

        plt.axvline(
            c["time"],
            color=colors[idx],
            linestyle="--",
            linewidth=2
        )

        plt.text(
            c["time"],
            0,
            f"#{idx+1}"
        )

    plt.xlabel("Seconds")
    plt.ylabel("Amplitude")

    plt.tight_layout()

    image_path = "waveform.png"

    plt.savefig(image_path)

    plt.close()

    return image_path


def process(track_a_file, track_b_file):

    candidates_b = analyze_song(track_b_file)

    df = pd.DataFrame([
        {
            "Rank": idx + 1,
            "Time": round(c["time"], 2),
            "Score": round(c["score"], 3),
            "Bonus": round(c["bonus"], 3),
            "Energy": round(c["energy_growth"], 3),
            "Beat": round(c["beat_strength"], 3),
            "VocalGap": round(c["vocal_gap"], 3),
            "VocalEntrance": round(c["vocal_entrance"], 3),
            "DrumEntrance": round(c["drum_entrance"], 3),
        }
        for idx, c in enumerate(candidates_b[:5])
    ])

    waveform = build_waveform(
        track_b_file,
        candidates_b
    )

    transition_info = f"""
Track A: {track_a_file.split('/')[-1]}

Track B: {track_b_file.split('/')[-1]}

Highlights found: {len(candidates_b)}

RL status: not trained yet
"""

    outputs = [
        waveform,
        df,
        transition_info
    ]

    for i in range(5):

        if i < len(candidates_b):
            outputs.append(
                candidates_b[i]["file"]
            )
        else:
            outputs.append(None)

    return outputs

with gr.Blocks(title="Music Highlight Detector") as demo:

    gr.Markdown(
        "# 🎵 Music Highlight Detector"
    )

    with gr.Row():

        track_a = gr.Audio(
            type="filepath",
            label="Track A"
        )

        track_b = gr.Audio(
            type="filepath",
            label="Track B"
        )

    analyze_btn = gr.Button(
        "Analyze Transition"
    )

    waveform = gr.Image(
        label="Waveform"
    )

    transition_box = gr.Textbox(
        label="Transition Info",
        lines=8
    )

    table = gr.Dataframe(
        label="Candidates"
    )

    with gr.Row():

        h1 = gr.Audio(label="Top 1")
        h2 = gr.Audio(label="Top 2")
        h3 = gr.Audio(label="Top 3")
        h4 = gr.Audio(label="Top 4")
        h5 = gr.Audio(label="Top 5")

    analyze_btn.click(
        process,
        inputs=song_input,
        outputs=[
            waveform,
            table,
            transition_box,
            h1,
            h2,
            h3,
            h4,
            h5
        ]
    )

demo.launch()