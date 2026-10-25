from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

LANES = ("vocals", "drums", "bass", "other")
LENGTH_CHOICES = (4, 8, 16)
KEY_SHIFTS = (-1, 0, 1)
EQ_LEVELS_DB = (-12.0, -6.0, -3.0, 0.0, 3.0)
FADE_STEPS = 8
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
    key_shift: int
    a_lanes: dict
    b_lanes: dict

    @classmethod
    def random(cls, rng: np.random.Generator, n_exit: int, n_entry: int,
               allow_shift: bool = True) -> "Recipe":
        def lane() -> LaneSetting:
            k = int(rng.integers(0, FADE_STEPS))          # 0..7
            j = int(rng.integers(k + 1, FADE_STEPS + 1))  # k+1..8
            eq = [float(EQ_LEVELS_DB[int(rng.integers(len(EQ_LEVELS_DB)))]) for _ in range(3)]
            return LaneSetting(eq[0], eq[1], eq[2], k / FADE_STEPS, j / FADE_STEPS)

        return cls(
            exit_choice=int(rng.integers(n_exit)),
            entry_choice=int(rng.integers(n_entry)),
            length_bars=int(LENGTH_CHOICES[int(rng.integers(len(LENGTH_CHOICES)))]),
            key_shift=int(KEY_SHIFTS[int(rng.integers(len(KEY_SHIFTS)))]) if allow_shift else 0,
            a_lanes={l: lane() for l in LANES},
            b_lanes={l: lane() for l in LANES},
        )

    def to_dict(self) -> dict:
        return {
            "exit_choice": self.exit_choice,
            "entry_choice": self.entry_choice,
            "length_bars": self.length_bars,
            "key_shift": self.key_shift,
            "a_lanes": {l: asdict(s) for l, s in self.a_lanes.items()},
            "b_lanes": {l: asdict(s) for l, s in self.b_lanes.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Recipe":
        return cls(
            exit_choice=d["exit_choice"],
            entry_choice=d["entry_choice"],
            length_bars=d["length_bars"],
            key_shift=d["key_shift"],
            a_lanes={l: LaneSetting(**s) for l, s in d["a_lanes"].items()},
            b_lanes={l: LaneSetting(**s) for l, s in d["b_lanes"].items()},
        )
