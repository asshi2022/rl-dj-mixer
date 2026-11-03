# Highlights detector + RL DJ stitch

Thesis project. Three parts share one package, `highlights_detector/`:

- **Highlights detector** — finds the top-5 "highlight" moments of a song (vocal entries
  found with Demucs stems + Silero VAD, scored by a heuristic scorer).
- **RL DJ, Stage 1 — two-track stitch** (`highlights_detector/rl_dj/`) — joins track A into
  track B the way a DJ would: it analyses both tracks (Demucs stems, beat/downbeat grid,
  key, per-bar profiles, entry/exit candidates), searches the transition recipe (exit point,
  drop of B, length, per-stem fades/EQ, key shift) against a listener-oriented reward, and
  renders one continuous track (44.1 kHz stereo). Outside the transition the original audio
  files play. The roadmap is in
  `docs/superpowers/specs/2026-10-20-rl-dj-stitch-and-roadmap-design.md`.
- **Learned models** (`highlights_detector/ml/`) — a classifier that tells whether two songs
  fit together and an RL agent (contextual bandit: a policy that learns from a critic
  fitted on rendered transitions) that
  plans the transition. On 400 pairs of unseen artists one recipe of the agent earns 7.72
  points, written DJ rules 7.07, the best of 30 random recipes 8.06; the web mixer renders 10
  of the agent's recipes and keeps the best. The classifier is right on 87 % of the pairs. The
  points come from our own formula; listeners have not judged the transitions yet.

## Install

Python 3.11, Windows (Git Bash or PowerShell). An NVIDIA GPU is strongly recommended
(Demucs separation and the `beat_this` beat tracker run on CUDA; CPU works, but slowly).

```bash
python -m venv venv
venv/Scripts/python.exe -m pip install -r requirements.txt
venv/Scripts/python.exe scripts/install_rubberband.py   # Rubber Band CLI -> tools/rubberband/
```

- `requirements.txt` pins the CUDA 12.1 builds of torch/torchaudio (via the PyTorch extra
  index). On a machine without CUDA remove the `+cu121` suffixes to get the CPU builds.
- Rubber Band is optional: without it the key shift of B is disabled (the UI says so) and
  time-stretching uses the built-in phase vocoder. `RUBBERBAND_PATH` can point to an
  existing `rubberband` binary instead.

Caches (`cache/analysis`, `cache/ui`, `cache/stitch`) live under the project root;
Demucs stems are written next to each song in `separated/htdemucs/<song>/`.

## Run

**Web mixer**: pick two songs (YouTube search, YouTube link or your own files), get one
mixed track to play or download. Opens http://127.0.0.1:8000:

```bash
venv/Scripts/python.exe -m highlights_detector.web [--port 8000] [--no-browser]
```

It needs `ffmpeg` and Node.js on PATH (`yt-dlp` uses Node for YouTube). Downloads are kept in
`data/youtube/`, uploads in `data/uploads/`, the 20 newest mixes in `cache/mixes/`. If YouTube
downloads stop working, update yt-dlp: `pip install -U "yt-dlp[default]"`. YouTube's terms do
not allow downloading: use it for local experiments only, and FMA tracks for anything shown
or published.

The page also suggests songs that go well after track A, shows how a transition is built, the
results of the experiments (`/results.html`) and a blind listening test (`/listen.html`). The
trained models are in `highlights_detector/ml/trained/`; without them the mixer uses the search.

Research UI (Gradio; the "🎚 Stitch" tab holds the two-track stitch):

```bash
venv/Scripts/python.exe -m highlights_detector
```

Command line, one stitch:

```bash
venv/Scripts/python.exe -m highlights_detector.rl_dj.stitch A.mp3 B.mp3 -o out.wav [-n 120] [--seed 0]
```

`-n` is the number of search samples (more = slower, usually better). Without `-o` the
output goes to `cache/stitch/<A>__<B>.wav`.

Batch of stitches for listening checkpoints (full files + previews + `summary.csv` /
`summary.md`; rows marked `CHECK GRID` are beat-matched pairs whose A beats land more than 30 ms (median) or 50 ms (p90) off B's beats):

```bash
venv/Scripts/python.exe scripts/batch_stitch.py --tracks data/fma/tracks --pairs 8 [--previews-only]
```

## Test data (FMA)

`scripts/download_fma_subset.py` pulls a genre-balanced subset of full-length tracks out of
the remote `fma_full` archive with HTTP range requests (resumable). It needs the FMA
metadata (`fma_metadata.zip` from https://github.com/mdeff/fma, unpacked to
`data/fma/fma_metadata/`):

```bash
venv/Scripts/python.exe scripts/download_fma_subset.py --target-gb 15   # -> data/fma/tracks
```

## Training the models

Needs the FMA tracks above. Everything in order (several hours, safe to stop and start again;
data goes to `data/ml/`, the log to `data/ml/night.log`):

```bash
venv/Scripts/python.exe -m highlights_detector.ml.night --tracks 500
venv/Scripts/python.exe -m highlights_detector.ml.summary       # export the models and results
venv/Scripts/python.exe -m highlights_detector.ml.extra_tests   # more checks on the test split
venv/Scripts/python.exe -m highlights_detector.ml.summary       # add those checks to the page
venv/Scripts/python.exe -m highlights_detector.ml.listening     # clips for the listening test
venv/Scripts/python.exe -m highlights_detector.ml.listening --results   # count the votes
```

The reports in `docs/reports/` are built by `figures_stage*.py`, `tempo_check.py` and
`stage*.py` (need `python-docx`).

## Tests

```bash
venv/Scripts/python.exe -m pytest tests -q                 # full suite (~4 min)
venv/Scripts/python.exe -m pytest tests -q -m "not slow"   # skip tests needing real audio/GPU
```
