from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

LANES = ("vocals", "drums", "bass", "other")
LENGTH_CHOICES = (4, 8, 16)
TEMPO_PLANS = ("A", "B", "mid")
BEATS_PER_BAR = 4
MAX_EXITS = 8
MAX_ENTRIES = 3


@dataclass(frozen=True)
class LaneSetting:
    eq_low: float
    eq_mid: float
    eq_high: float
    fade_start: float
    fade_end: float


@dataclass(frozen=True)
class Recipe:
    exit_choice: int
    entry_choice: int
    length_bars: int
    tempo_plan: str
    phase_offset: float
    a_lanes: dict
    b_lanes: dict

    @classmethod
    def random(cls, rng: np.random.Generator, n_exit: int, n_entry: int) -> "Recipe":
        def lane() -> LaneSetting:
            fs = float(rng.uniform(0.0, 0.6))
            fe = float(rng.uniform(max(fs, 0.4), 1.0))
            return LaneSetting(
                eq_low=float(rng.uniform(-12.0, 6.0)),
                eq_mid=float(rng.uniform(-12.0, 6.0)),
                eq_high=float(rng.uniform(-12.0, 6.0)),
                fade_start=fs,
                fade_end=fe,
            )

        return cls(
            exit_choice=int(rng.integers(n_exit)),
            entry_choice=int(rng.integers(n_entry)),
            length_bars=int(rng.choice(LENGTH_CHOICES)),
            tempo_plan=str(rng.choice(TEMPO_PLANS)),
            phase_offset=float(rng.uniform(0.0, 1.0)),
            a_lanes={l: lane() for l in LANES},
            b_lanes={l: lane() for l in LANES},
        )

    def to_dict(self) -> dict:
        return {
            "exit_choice": self.exit_choice,
            "entry_choice": self.entry_choice,
            "length_bars": self.length_bars,
            "tempo_plan": self.tempo_plan,
            "phase_offset": self.phase_offset,
            "a_lanes": {l: asdict(s) for l, s in self.a_lanes.items()},
            "b_lanes": {l: asdict(s) for l, s in self.b_lanes.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Recipe":
        return cls(
            exit_choice=d["exit_choice"],
            entry_choice=d["entry_choice"],
            length_bars=d["length_bars"],
            tempo_plan=d["tempo_plan"],
            phase_offset=d["phase_offset"],
            a_lanes={l: LaneSetting(**s) for l, s in d["a_lanes"].items()},
            b_lanes={l: LaneSetting(**s) for l, s in d["b_lanes"].items()},
        )
