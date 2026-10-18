from textwrap import indent
import numpy as np
import librosa
import torchaudio

from silero_vad import (
    load_silero_vad,
    get_speech_timestamps
)

from pydub import AudioSegment

from separate import run_demucs, find_separated_files, move_files
import os

def analyze_song(SONG_FILE):
    print(SONG_FILE)
    SONG_DIR = os.path.dirname(SONG_FILE)
    print(SONG_DIR+f'\\{SONG_FILE[:-4]}\\separated')
    for _ in range(10):
        print('\n')
    if not os.path.exists(SONG_DIR+'\\separated'):
        print("Starting separation...")
        run_demucs(SONG_FILE)

        print("Locating output files...")
        vocals_src, drums_src = find_separated_files(SONG_FILE)

        print("Saving results...")
        move_files(vocals_src, drums_src)


        
        

        print("DONE:")
        # print(f"Vocals -> {VOCALS_FILE}")
        # print(f"Drums  -> {DRUMS_FILE}")
    else:
        print("No need to separate")
    # return 0
    VOCALS_FILE = SONG_DIR+'\\separated\\htdemucs\\'+SONG_FILE[SONG_FILE.rfind('\\')+1:-4]+"\\vocals.wav"
    DRUMS_FILE = SONG_DIR+'\\separated\\htdemucs\\'+SONG_FILE[SONG_FILE.rfind('\\'):-4]+"\\drums.wav"

    OUTPUT_FILE = "highlight.mp3"

    PRE_SECONDS = 1.5
    POST_SECONDS = 12


    def normalize(x):
        x = np.asarray(x)

        if np.max(x) == np.min(x):
            return np.zeros_like(x)

        return (x - np.min(x)) / (np.max(x) - np.min(x))


    print("Loading VAD...")

    vad_model = load_silero_vad()
    print("vocals:", VOCALS_FILE)

    wav, sr = torchaudio.load(VOCALS_FILE)
    vocals_audio, vocals_sr = librosa.load(
        VOCALS_FILE,
        sr=None
    )

    vocals_rms = librosa.feature.rms(
        y=vocals_audio,
        frame_length=2048,
        hop_length=512
    )[0]

    vocals_rms = normalize(vocals_rms)

    target_sr = 16000

    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
        sr = target_sr

    speech_segments = get_speech_timestamps(
        wav[0],
        vad_model,
        sampling_rate=sr
    )

    if not speech_segments:
        raise RuntimeError("Вокал не найден")

    prev_gap = 0

    print(f"Found {len(speech_segments)} vocal segments")

    # ---------------------------------------------------
    # Анализ ударных
    # ---------------------------------------------------

    drums, drums_sr = librosa.load(
        DRUMS_FILE,
        sr=None
    )

    onset = librosa.onset.onset_strength(
        y=drums,
        sr=drums_sr
    )

    onset = normalize(onset)

    # ---------------------------------------------------
    # Анализ всей песни
    # ---------------------------------------------------

    song, song_sr = librosa.load(
        SONG_FILE,
        sr=None
    )
    song_duration = len(song) / song_sr

    rms = librosa.feature.rms(
        y=song,
        frame_length=2048,
        hop_length=512
    )[0]

    rms = normalize(rms)

    # ---------------------------------------------------
    # Индекс кадров -> время
    # ---------------------------------------------------

    frame_times = librosa.frames_to_time(
        np.arange(len(rms)),
        sr=song_sr,
        hop_length=512
    )

    # ---------------------------------------------------
    # Ищем лучший момент
    # ---------------------------------------------------

    candidates = []

    for segment in speech_segments:

        vocal_start = segment["start"] / sr

        idx = int(vocal_start * song_sr / 512)

        if idx < 30:
            continue

        before_energy = np.mean(
            rms[max(0, idx - 30):idx]
        )

        after_energy = np.mean(
            rms[idx:min(len(rms), idx + 30)]
        )

        energy_growth = after_energy - before_energy

        prev_gap = 0

        for prev_seg in speech_segments:

            prev_end = prev_seg["end"] / sr

            if prev_end < vocal_start:
                prev_gap = vocal_start - prev_end

        vocal_gap_score = min(prev_gap / 8.0, 1.0)

        if idx >= len(onset):
            continue

        beat_strength = onset[idx]
        drum_before = np.mean(
            onset[max(0, idx - 30):idx]
        )

        drum_after = np.mean(
            onset[idx:min(len(onset), idx + 30)]
        )

        drum_entrance = drum_after - drum_before
        vocals_idx = int(vocal_start * vocals_sr / 512)

        if vocals_idx >= len(vocals_rms):
            continue

        vocal_before = np.mean(
            vocals_rms[max(0, vocals_idx - 30):vocals_idx]
        )

        vocal_after = np.mean(
            vocals_rms[
                vocals_idx:
                min(len(vocals_rms), vocals_idx + 30)
            ]
        )

        vocal_entrance = vocal_after - vocal_before

        vocal_peak_score = vocals_rms[vocals_idx]

        song_before = np.mean(
            rms[max(0, idx - 60):idx]
        )

        song_after = np.mean(
            rms[idx:min(len(rms), idx + 60)]
        )

        silence_break = song_after - song_before

        rms_smooth = np.convolve(rms, np.ones(5)/5, mode="same")
        rms_diff = np.diff(rms_smooth, prepend=rms_smooth[0])

        score = (
            energy_growth * 0.15 +
            beat_strength * 0.10 +
            drum_entrance * 0.20 +
            vocal_entrance * 0.30 +
            vocal_peak_score * 0.15 +
            vocal_gap_score * 0.25 +
            silence_break * 0.20 +
            rms_smooth[idx] * 0.05
        )

        bonus = 0

        # ---------------------------------------------------
        # Vocal gap (чем дольше тишина — тем сильнее вход)
        # ---------------------------------------------------
        bonus += vocal_gap_score * 0.35

        # ---------------------------------------------------
        # Vocal entrance (резкий вход вокала)
        # ---------------------------------------------------
        bonus += np.clip(vocal_entrance, 0, 1) * 0.9

        # ---------------------------------------------------
        # Drum entrance (резкий вход битов)
        # ---------------------------------------------------
        bonus += np.clip(drum_entrance, 0, 1) * 1.3

        # ---------------------------------------------------
        # Синергия: вокал + драмы вместе (эффект "drop")
        # ---------------------------------------------------
        synergy = vocal_entrance * drum_entrance
        bonus += np.clip(synergy, 0, 1) * 0.80

        # ---------------------------------------------------
        # Пиковый вокал (энергия вокала)
        # ---------------------------------------------------
        bonus += vocal_peak_score * 0.4

        # ---------------------------------------------------
        # Резкий контраст громкости (эмоциональный скачок)
        # ---------------------------------------------------
        bonus += np.clip(silence_break, 0, 1) * 0.6

        # ---------------------------------------------------
        # Рост энергии трека
        # ---------------------------------------------------
        bonus += np.clip(energy_growth, 0, 1) * 0.8

        # ---------------------------------------------------
        # Битовая активность (чем выше, тем больше шанс drop)
        # ---------------------------------------------------
        bonus += np.clip(beat_strength, 0, 1) * 0.8

        # ---------------------------------------------------
        # ФИНАЛЬНЫЙ score
        # ---------------------------------------------------
        score += bonus
        time_penalty = 1.0 - (vocal_start / song_duration)
        score *= (0.6 + 0.4 * time_penalty)
        if (score, vocal_start) not in candidates:
            candidates.append({
                "time": vocal_start,
                "score": score,

                "energy_growth": energy_growth,
                "beat_strength": beat_strength,

                "drum_entrance": drum_entrance,

                "vocal_gap": vocal_gap_score,
                "vocal_entrance": vocal_entrance,
                "vocal_peak": vocal_peak_score,

                "silence_break": silence_break,

                "rms": rms_smooth[idx],
                "rms_diff": abs(rms_diff[idx]),

                "time_penalty": time_penalty,
                "bonus": bonus,
            })
    # ---------------------------------------------------
    # Проверка уверенности
    # ---------------------------------------------------
    candidates.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    for i, candidate in enumerate(candidates[:5], start=1):

        print()
        print("=" * 50)
        print(f"Candidate #{i}")
        print("=" * 50)

        print(f"Time          : {candidate['time']:.2f}s")
        print(f"Score         : {candidate['score']:.4f}")

        print(f"Bonus         : {candidate['bonus']:.4f}")

        print(f"Energy growth : {candidate['energy_growth']:.4f}")
        print(f"Beat strength : {candidate['beat_strength']:.4f}")

        print(f"Drum entrance : {candidate['drum_entrance']:.4f}")

        print(f"Vocal gap     : {candidate['vocal_gap']:.4f}")
        print(f"Vocal entrance: {candidate['vocal_entrance']:.4f}")
        print(f"Vocal peak    : {candidate['vocal_peak']:.4f}")

        print(f"Silence break : {candidate['silence_break']:.4f}")

        print(f"RMS level     : {candidate['rms']:.4f}")
        print(f"RMS change    : {candidate['rms_diff']:.4f}")
        audio = AudioSegment.from_file(
            SONG_FILE
        )

        start_ms = max(
            0,
            int((candidate['time'] - PRE_SECONDS) * 1000)
        )

        end_ms = int(
            (candidate['time'] + POST_SECONDS) * 1000
        )

        clip = audio[start_ms:end_ms]

        highlight_path = os.path.join(
            SONG_DIR,
            "highlights",
            f"{i}.mp3"
        )

        os.makedirs(os.path.dirname(highlight_path), exist_ok=True)

        clip.export(
            highlight_path,
            format="mp3"
        )

        candidate["file"] = highlight_path

        print(f"Saved -> {highlight_path}")
    
    return candidates