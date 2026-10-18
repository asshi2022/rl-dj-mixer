from pathlib import Path
import subprocess
import sys


class DemucsSeparator:

    MODEL = "htdemucs"

    def separate(self, song_file: str) -> tuple[str, str]:
        song_path = Path(song_file)
        vocals, drums = self._stem_paths(song_path)

        # Only skip separation when the actual stems already exist. A leftover
        # (possibly empty) "separated" directory must not short-circuit this.
        if not (vocals.exists() and drums.exists()):
            self._run_demucs(song_path)

        if not vocals.exists():
            raise FileNotFoundError(vocals)
        if not drums.exists():
            raise FileNotFoundError(drums)

        return str(vocals), str(drums)

    def _stem_paths(self, song_path: Path) -> tuple[Path, Path]:
        stem_dir = song_path.parent / "separated" / self.MODEL / song_path.stem
        return stem_dir / "vocals.wav", stem_dir / "drums.wav"

    def _run_demucs(self, song_path: Path) -> None:
        output_dir = song_path.parent / "separated"

        cmd = [
            sys.executable,
            "-m",
            "demucs",
            "-n",
            self.MODEL,
            "-o",
            str(output_dir),
            str(song_path),
        ]

        subprocess.run(cmd, check=True)
