import argparse
import threading
import webbrowser

import uvicorn

from .server import create_app


def main() -> None:
    p = argparse.ArgumentParser(prog="python -m highlights_detector.web",
                                description="Pick two songs, get one mixed track.")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true", help="do not open the page")
    args = p.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"Mixer: {url}  (Ctrl+C stops it)", flush=True)
    uvicorn.run(create_app(), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
