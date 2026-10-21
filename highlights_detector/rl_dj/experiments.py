from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf


def save_experiment(root, recipe, metrics, mix: np.ndarray, sr: int) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    existing = [int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()]
    idx = (max(existing) + 1) if existing else 1
    folder = root / f"{idx:04d}"
    folder.mkdir()
    (folder / "recipe.json").write_text(json.dumps(recipe.to_dict(), indent=2))
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2))
    sf.write(folder / "transition.wav", np.asarray(mix, dtype=np.float32), sr)
    return folder
