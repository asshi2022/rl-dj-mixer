import os
import shutil
import subprocess
import sys

os.environ["TORCHAUDIO_BACKEND"] = "soundfile"
# SONG_FILE = "test.mp3"
VOCALS_FILE = "vocals.wav"
DRUMS_FILE = "drums.wav"

MODEL = "htdemucs"  # лучший стандартный вариант

def run_demucs(SONG_FILE):
    SONG_DIR = os.path.dirname(SONG_FILE)
    cmd = [
        sys.executable,  # ← ВАЖНО: текущий python из venv
        "-m", "demucs",
        "-n", "htdemucs",
        "-o", SONG_DIR+'\separated',
        SONG_FILE
    ]
    subprocess.run(cmd, check=True)

def find_separated_files(SONG_FILE):
    SONG_DIR = os.path.dirname(SONG_FILE)
    """
    Demucs создаёт папку вида:
    separated/htdemucs/song/
        vocals.wav
        drums.wav
        bass.wav
        other.wav
    """
    base_name = os.path.splitext(os.path.basename(SONG_FILE))[0]
    print(base_name)
    out_dir = os.path.join(SONG_DIR+"\separated", MODEL, base_name)
    print(out_dir)

    vocals_path = os.path.join(out_dir, "vocals.wav")
    drums_path = os.path.join(out_dir, "drums.wav")
    print(vocals_path)
    print(drums_path)

    return vocals_path, drums_path

def move_files(vocals_src, drums_src):
    if not os.path.exists(vocals_src):
        raise FileNotFoundError(f"Vocals not found: {vocals_src}")
    if not os.path.exists(drums_src):
        raise FileNotFoundError(f"Drums not found: {drums_src}")

    shutil.copy(vocals_src, VOCALS_FILE)
    shutil.copy(drums_src, DRUMS_FILE)

def main():
    print("Starting separation...")

    run_demucs()

    print("Locating output files...")
    vocals_src, drums_src = find_separated_files()

    print("Saving results...")
    move_files(vocals_src, drums_src)

    print("DONE:")
    print(f"Vocals -> {VOCALS_FILE}")
    print(f"Drums  -> {DRUMS_FILE}")

if __name__ == "__main__":
    main()