"""Figures of report 1.  Run from the project root: python docs/reports/figures_stage1.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from highlights_detector.ml.actions import FLAT, HEAD, LANE_FIELDS, dj_rules, top_pairs  # noqa: E402
from highlights_detector.ml.store import ML_ROOT, StoredTrack, pair_context  # noqa: E402
from highlights_detector.rl_dj.keys import camelot_distance, camelot_score  # noqa: E402
from highlights_detector.rl_dj.recipe import LANES  # noqa: E402

OUT = Path(__file__).parent / "figures" / "stage1"
BLUE, ORANGE, INK, INK2, GRID, AXIS = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
PALE = "#eaf3fe"
LANE_UA = {"vocals": "Вокал", "drums": "Ударні", "bass": "Бас", "other": "Інше"}
plt.rcParams.update({
    "font.family": "Segoe UI", "font.size": 11, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": .8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight", "savefig.pad_inches": .08})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)


def track_profile():
    """Loudness, vocals, bass, drums per bar of one real track with its exits and entries."""
    t = StoredTrack(ML_ROOT / "tracks" / "114545").analysis
    rows = [("Гучність", np.clip(10 ** ((t.bar_loudness_db - t.bar_loudness_db.max()) / 20), 0, 1)),
            ("Вокал", t.bar_vocal), ("Бас", t.bar_bass), ("Ударні", t.bar_drums)]
    fig, axes = plt.subplots(4, 1, figsize=(7.4, 4.6), sharex=True)
    x = np.arange(len(rows[0][1]))
    for ax, (name, y) in zip(axes, rows):
        ax.fill_between(x, 0, y, step="post", color=BLUE, alpha=.18, lw=0)
        ax.step(x, y, where="post", color=BLUE, lw=1.5)
        ax.set_ylim(0, 1.08); ax.set_yticks([0, 1]); ax.set_ylabel(name, rotation=0, ha="right", va="center")
        for e in t.exits:
            ax.axvline(e.bar, color=INK, lw=1.1, ls=(0, (4, 3)))
        for e in t.entries:
            ax.axvline(e.bar, color=ORANGE, lw=1.8)
    top = axes[0].get_xaxis_transform()
    for e in t.entries:
        axes[0].text(e.bar, 1.06, "вхід", transform=top, ha="center", va="bottom", fontsize=10)
    for k, e in enumerate(sorted(t.exits, key=lambda e: e.bar)):
        axes[0].text(e.bar, 1.06, f"вихід {k + 1}", transform=top, ha="right" if k == 0 else "left",
                     va="bottom", fontsize=10)
    axes[-1].set_xlim(0, len(x)); axes[-1].set_xlabel("Номер такту")
    save(fig, "track_profile")
    print("profile:", t.bpm, t.camelot, [e.bar for e in t.exits], [e.bar for e in t.entries], t.n_bars)


def transition_scheme():
    """The fades of the DJ-rules recipe, read from the engine itself."""
    a, b = (StoredTrack(ML_ROOT / "tracks" / i) for i in ("21228", "147021"))
    ctx = pair_context(a, b)
    v = dj_rules(ctx)
    assert (v[HEAD + 2::LANE_FIELDS] == FLAT).all()
    fades = np.array(v[HEAD:]).reshape(2, 4, LANE_FIELDS)[:, :, :2]
    fig, axes = plt.subplots(4, 1, figsize=(7.4, 4.4), sharex=True)
    for k, (ax, lane) in enumerate(zip(axes, LANES)):
        for side, color, name in ((0, BLUE, "трек A"), (1, ORANGE, "трек B")):
            s, e = fades[side, k]
            xs = [-2, s, e, 10]
            ys = [1, 1, 0, 0] if side == 0 else [0, 0, 1, 1]
            ax.plot(xs, ys, color=color, lw=2, label=name, ls="-" if side == 0 else (0, (5, 1.5)))
        ax.axvspan(0, 8, color=PALE, lw=0, zorder=0)
        ax.set_ylim(-.12, 1.15); ax.set_yticks([0, 1]); ax.set_xlim(-2, 10)
        ax.set_ylabel(LANE_UA[lane], rotation=0, ha="right", va="center")
    axes[0].legend(loc="lower center", bbox_to_anchor=(.5, 1.02), ncol=2, frameon=False)
    axes[-1].set_xticks(range(-2, 11, 2)); axes[-1].set_xlabel("Такти від початку переходу")
    save(fig, "transition_scheme")


def key_heatmap():
    codes = [f"{n}{m}" for m in "AB" for n in range(1, 13)]
    s = np.array([[camelot_score(camelot_distance(p, q)) for q in codes] for p in codes])
    levels = [0, .4, .8, 1.0]
    colors = ["#f3f6fa", "#b6d5f8", "#519ced", "#0f4a96"]
    idx = np.searchsorted(levels, s - 1e-9)
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.pcolormesh(idx, cmap=ListedColormap(colors), vmin=0, vmax=3, edgecolors="white", lw=1.2)
    ax.set_xticks(np.arange(24) + .5, codes, fontsize=8, rotation=90); ax.set_yticks(np.arange(24) + .5, codes, fontsize=8.5)
    ax.tick_params(length=0); ax.invert_yaxis(); ax.set_aspect("equal")
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlabel("Тональність треку B"); ax.set_ylabel("Тональність треку A")
    names = ["0 – несумісні", "0,4 – допустимі", "0,8 – сумісні", "1 – однакові"]
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in colors], names, loc="lower center",
              bbox_to_anchor=(.5, 1.01), ncol=4, frameon=False, fontsize=9, handlelength=1.1, columnspacing=1.2)
    save(fig, "key_heatmap")


def box(ax, x, y, w, h, text, fc=PALE, ec=BLUE, size=10.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, weight=weight, linespacing=1.35)


def arrow(ax, p, q, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13, lw=1.4, color=INK2,
                                 shrinkA=2, shrinkB=2, connectionstyle=f"arc3,rad={rad}"))


def canvas(w, h, sx, sy):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, sx); ax.set_ylim(0, sy); ax.axis("off")
    return fig, ax


def rl_loop():
    fig, ax = canvas(7.4, 3.5, 10, 4.6)
    box(ax, .2, 2.7, 3.4, 1.5, "Агент\nполітика π(a | s)", weight="bold")
    box(ax, 6.4, 2.7, 3.4, 1.5, "Середовище\nрендер переходу A → B", fc="#fef0e8", ec=ORANGE, weight="bold")
    box(ax, 6.4, .3, 3.4, 1.3, "Функція винагороди\nоцінка звучання", fc="white", ec=AXIS)
    arrow(ax, (3.6, 3.75), (6.4, 3.75)); arrow(ax, (6.4, 3.1), (3.6, 3.1))
    ax.text(5, 3.95, "дія a: рецепт", ha="center", va="bottom", fontsize=10)
    ax.text(5, 2.92, "стан s:\nознаки пари", ha="center", va="top", fontsize=10)
    arrow(ax, (8.1, 2.7), (8.1, 1.6)); ax.text(8.25, 2.15, "аудіо", va="center", fontsize=10)
    ax.plot([6.4, 1.9], [.95, .95], color=INK2, lw=1.4); arrow(ax, (1.9, .93), (1.9, 2.7))
    ax.text(4.1, 1.05, "винагорода r", ha="center", va="bottom", fontsize=10)
    save(fig, "rl_loop")


def timeline():
    """Publications and products cited in the text, by approach."""
    lanes = ["Правила й пошук", "Генеративні моделі", "Навчання з підкріпленням", "Комерційні застосунки"]
    items = [(0, 2014, "AutoMashUpper", 1), (0, 2017, "Bittner та ін.", -1), (0, 2018, "Vande Veire,\nDe Bie", 1),
             (0, 2024, "Mosaikbox", 1), (1, 2022, "DJtransGAN", 1), (1, 2026, "DJustify", 1),
             (2, 2015, "DJ-MC", 1), (2, 2019, "DeepFADE", 1), (2, 2023, "Tomasi та ін.", 1),
             (3, 2020, "djay Pro AI", 1), (3, 2025, "AutoMix,\nSpotify Mix", 1)]
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for k in range(4):
        ax.axhline(-k, color=GRID, lw=1, zorder=0)
    for lane, year, name, side in items:
        c = ORANGE if lane == 2 else BLUE
        ax.plot(year, -lane, "o", ms=9, color=c, mec="white", mew=1.5)
        ax.text(year, -lane + .17 * side, name, ha="center", va="bottom" if side > 0 else "top",
                fontsize=9.5, linespacing=1.1)
    ax.set_yticks([0, -1, -2, -3], lanes, color=INK); ax.tick_params(axis="y", length=0)
    ax.set_xlim(2013, 2027); ax.set_xticks(range(2014, 2027, 2)); ax.set_ylim(-3.35, .65)
    ax.spines["left"].set_visible(False)
    save(fig, "timeline")


def pipeline():
    fig, ax = canvas(7.4, 2.2, 13, 4.6)
    ax.set_ylim(.8, 4.6)
    steps = ["Розділення\nна стеми", "Долі, такти,\nтемп", "Тональність,\nструктура", "Вибір точок\nі рецепта", "Розтягування\nта зведення"]
    w = 2.2
    for k, s in enumerate(steps):
        x = .15 + k * 2.6
        learned = k == 3
        box(ax, x, 2.4, w, 1.5, s, fc="#fef0e8" if learned else PALE, ec=ORANGE if learned else BLUE, size=9.5,
            weight="bold" if learned else "normal")
        if k < 4:
            arrow(ax, (x + w, 3.15), (x + 2.6, 3.15))
    ax.text(.15, 4.1, "трек A, трек B", fontsize=9.5, va="bottom", color=INK2)
    ax.text(12.75, 4.1, "готовий перехід", fontsize=9.5, va="bottom", ha="right", color=INK2)
    ax.annotate("", (7.75, 2.1), (.15, 2.1), arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.4))
    ax.text(3.95, 1.9, "готові методи аналізу музики", ha="center", va="top", fontsize=9.5)
    ax.annotate("", (10.15, 2.1), (7.95, 2.1), arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.4))
    ax.text(9.05, 1.9, "тут потрібне рішення,\nякого вчиться агент", ha="center", va="top", fontsize=9.5)
    save(fig, "pipeline")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (track_profile, transition_scheme, key_heatmap, rl_loop, timeline, pipeline):
        f()
