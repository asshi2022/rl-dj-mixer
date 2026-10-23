"""Download the Rubber Band CLI (Windows) into tools/rubberband/."""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://breakfastquay.com/files/releases/rubberband-4.0.0-gpl-executable-windows.zip"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "tools" / "rubberband"


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(URL) as r:
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(DEST)
    exes = sorted(DEST.rglob("rubberband.exe"))
    if not exes:
        print("rubberband.exe not found after extraction", file=sys.stderr)
        return 1
    print(exes[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
