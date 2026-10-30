from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import soundfile as sf


def _finite_or_none(v):
    """Strict JSON: non-finite floats (a NaN metric is "not measurable") become null."""
    if isinstance(v, (float, np.floating)) and not np.isfinite(v):
        return None
    return v


def save_experiment(root, recipe, metrics, mix: np.ndarray, sr: int) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    existing = [int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit()]
    idx = (max(existing) + 1) if existing else 1
    folder = root / f"{idx:04d}"
    folder.mkdir()
    (folder / "recipe.json").write_text(json.dumps(recipe.to_dict(), indent=2))
    clean = {k: _finite_or_none(v) for k, v in metrics.items()}
    (folder / "metrics.json").write_text(json.dumps(clean, indent=2, allow_nan=False))
    sf.write(folder / "transition.wav", np.asarray(mix, dtype=np.float32), sr)
    return folder
