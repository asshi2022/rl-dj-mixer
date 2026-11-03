"""Figures and numbers of report 3.  Run from the project root after the models are trained, the
extra tests are made and the results are exported:  python docs/reports/figures_stage3.py"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from figures_stage1 import AXIS, BLUE, GRID, INK, INK2, LANE_UA, ORANGE, PALE, ROOT, arrow, box, canvas
from figures_stage2 import FEATURE_UA, PART_UA, SEQ

sys.path.insert(0, str(ROOT))
from highlights_detector.ml.actions import HEAD, LANE_FIELDS  # noqa: E402
from highlights_detector.ml.store import ML_ROOT  # noqa: E402
from highlights_detector.rl_dj.recipe import FADE_STEPS, KEY_SHIFTS, LANES, LENGTH_CHOICES  # noqa: E402
from highlights_detector.rl_dj.reward import PENALTIES, WEIGHTS  # noqa: E402

OUT = Path(__file__).parent / "figures" / "stage3"
R = json.loads((ROOT / "highlights_detector" / "ml" / "trained" / "results.json").read_text(encoding="utf-8"))
MODELS = ML_ROOT / "models"
GREY = "#8a94a3"
MODEL_UA = {"logistic regression": "Логістична регресія", "random forest": "Випадковий ліс",
            "gradient boosting": "Градієнтний бустинг", "neural network": "Перцептрон",
            "pre-score rule": "Правило без навчання"}
METHOD_UA = {"one random recipe": "Випадковий рецепт", "crossfade": "Кросфейд", "DJ rules": "Правила діджея",
             "best of 10 random": "Найкращий з 10 випадкових", "best of 30 random": "Найкращий з 30 випадкових",
             "agent awr": "Агент: лише імітація", "agent critic": "Агент із критиком",
             "agent awr+ppo": "Агент: імітація, потім PPO"}
MORE_UA = {"exit_bars_left": "тактів після виходу", "entry_bars_before": "тактів до входу", "bpm_a": "темп A",
           "bpm_b": "темп B", "n_exits": "кількість виходів", "n_entries": "кількість входів",
           "tempo_sign": "B швидший за A", "fold": "кратність темпу", "minor_a": "A мінорний", "minor_b": "B мінорний",
           "entry_vocal": "вхід на вокалі", "entry_drop": "вхід на дропі"}
STEM_UA = {"loudness": "гучність", "vocal": "вокал", "bass": "бас", "drums": "ударні"}


def comma(v, d=2):
    return f"{v:.{d}f}".replace(".", ",").replace("-", "−")


def feature_name(name):
    if name in FEATURE_UA or name in MORE_UA:
        return FEATURE_UA.get(name) or MORE_UA[name]
    if name.startswith("key_distance_"):
        return f"відстань тон., зсув {name[-2:].replace('-', '−')}"
    side, stem, lo, hi = name.split("_")
    return f"{STEM_UA[stem]} {side.upper()}, такти {lo}…{hi}".replace("-", "−")


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)


def roc():
    c = R["classifier"]
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=(0, (4, 3)))
    for name, m in c["models"].items():
        main, rule = name == c["chosen"], name == "pre-score rule"
        ax.plot(*m["roc"], color=BLUE if main else ORANGE if rule else GREY, lw=2.4 if main or rule else 1.1,
                alpha=1 if main or rule else .7, zorder=3 if main or rule else 2,
                label=f"{MODEL_UA[name]}, AUC {comma(m['test']['roc_auc'], 3)}")
    ax.set_xlabel("Частка хибних тривог (FPR)"); ax.set_ylabel("Частка знайдених добрих пар (TPR)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.005); ax.grid(color=GRID, lw=.8); ax.set_aspect("equal")
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="none", fontsize=9)
    save(fig, "roc")


def confusion():
    c = np.array(R["classifier"]["models"][R["classifier"]["chosen"]]["test"]["confusion"])
    share = c / c.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.4, 3.4))
    ax.pcolormesh(share, cmap=SEQ, vmin=0, vmax=1, edgecolors="white", lw=2)
    for i in range(2):
        for j in range(2):
            ax.text(j + .5, i + .5, f"{c[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=12,
                    color="white" if share[i, j] > .5 else INK)
    ax.set_xticks([.5, 1.5], ["погана", "добра"]); ax.set_yticks([.5, 1.5], ["погана", "добра"]); ax.invert_yaxis()
    ax.set_xlabel("Відповідь моделі"); ax.set_ylabel("Справжній клас пари"); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    save(fig, "confusion")


def importance():
    items = list(R["classifier"]["importance"].items())[:10]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    v = [x for _, x in items]
    ax.barh(range(len(items)), v, color=BLUE, height=.62)
    for k, x in enumerate(v):
        ax.text(x + max(v) * .012, k, comma(x, 3), va="center", fontsize=9.5, color=INK2)
    ax.set_yticks(range(len(items)), [feature_name(n) for n, _ in items], color=INK); ax.invert_yaxis()
    ax.tick_params(axis="y", length=0); ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_xlabel("Зменшення ROC-AUC після перемішування ознаки")
    save(fig, "importance")


def methods():
    m = R["agent"]["methods"]
    main = "agent " + R["agent"]["chosen"].rsplit("_", 1)[0]
    rows = sorted((k for k in m if "foreign" not in k), key=lambda k: m[k]["reward"])
    fig, ax = plt.subplots(figsize=(7.4, 3.7))
    for y, name in enumerate(rows):
        v, agent = m[name], name.startswith("agent")
        c = BLUE if agent else GREY
        if v["reward_95"]:
            ax.plot(v["reward_95"], [y, y], color=c, lw=2)
        if v["seeds"]:
            ax.plot(v["seeds"], [y] * len(v["seeds"]), "o", ms=5, mfc="white", mec=c, mew=1.2)
        ax.plot(v["reward"], y, "o", ms=9, color=c, mec="white", mew=1.2, zorder=3)
        ax.text(1.01, y, comma(v["reward"]), transform=ax.get_yaxis_transform(), va="center", fontsize=10,
                weight="bold" if name == main else "normal")
    ax.set_yticks(range(len(rows)), [METHOD_UA[k] for k in rows], color=INK); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=.8); ax.set_xlabel("Середня винагорода на тестових парах")
    save(fig, "methods")


def curves():
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    for name, points in R["agent"]["curves"].items():
        x, y = np.array(points).T
        critic = name.startswith("critic")
        ax.plot(x / 1000, y, color=BLUE if critic else ORANGE, lw=1.7, ls="-" if critic else (0, (5, 1.5)),
                label=("агент із критиком" if critic else "імітація, потім PPO") if name.endswith("_0") else None)
    ax.set_xlabel("Оцінено переходів, тис."); ax.set_ylabel("Винагорода на валідації"); ax.grid(axis="y", color=GRID, lw=.8)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "curves")


def tries():
    e = R["extra"]
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    for key, c, name, style in (("best_of_agent", BLUE, "спроби агента", "-"), ("best_of_random", ORANGE, "випадкові рецепти", (0, (5, 1.5)))):
        x = [int(k) for k in e[key]]; y = list(e[key].values())
        ax.plot(x, y, marker="o", ms=6, mec="white", color=c, lw=2, ls=style, label=name)
    ax.axhline(e["agent"], color=INK2, lw=1.1, ls=(0, (2, 2)))
    ax.text(30, e["agent"], "один найімовірніший рецепт агента", ha="right", va="bottom", fontsize=9.5, color=INK2)
    ax.set_xticks([1, 2, 5, 10, 20, 30]); ax.set_xlabel("Кількість спроб на пару"); ax.set_ylabel("Найкраща винагорода")
    ax.grid(axis="y", color=GRID, lw=.8); ax.legend(frameon=False, loc="lower right")
    save(fig, "tries")


def parts():
    """Contribution of every reward part: the agent against the DJ rules."""
    a = json.loads((MODELS / "agent.json").read_text(encoding="utf-8"))["metrics"]
    mine, rules = a[f"agent {R['agent']['chosen']}"], a["DJ rules"]
    delta = {k: WEIGHTS[k] * (mine[k] - rules[k]) * (-1 if k in PENALTIES else 1) for k in PART_UA}
    order = sorted(delta, key=delta.get)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.barh(range(len(order)), [delta[k] for k in order], color=[BLUE if delta[k] > 0 else ORANGE for k in order], height=.62)
    ax.axvline(0, color=AXIS, lw=1)
    span = max(abs(v) for v in delta.values())
    for y, k in enumerate(order):
        ax.text(delta[k] + (.015 if delta[k] >= 0 else -.015) * span, y, comma(delta[k]).replace("−0,00", "0,00"), va="center",
                ha="left" if delta[k] >= 0 else "right", fontsize=9.5, color=INK2)
    ax.set_yticks(range(len(order)), [PART_UA[k] for k in order], color=INK); ax.tick_params(axis="y", length=0)
    ax.margins(x=.12); ax.grid(axis="x", color=GRID, lw=.8)
    ax.set_xlabel("Внесок у різницю «агент мінус правила діджея», балів")
    save(fig, "parts")
    return delta


def decisions():
    """Average fader position per stem over the test pairs, and the choice of length and shift."""
    actions = np.load(MODELS / "extra.npz")["actions"]
    t = np.linspace(0, 1, 101)
    fade = actions[:, HEAD:].reshape(len(actions), 2, 4, LANE_FIELDS)[..., :2] / FADE_STEPS
    pos = np.clip((t - fade[..., :1]) / np.maximum(fade[..., 1:] - fade[..., :1], 1e-6), 0, 1)
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.4), sharey=True)
    for k, (ax, lane) in enumerate(zip(axes, LANES)):
        for side, c, name in ((0, BLUE, "трек A"), (1, ORANGE, "трек B")):
            y = pos[:, side, k] if side else 1 - pos[:, side, k]
            ax.fill_between(t, *np.percentile(y, [10, 90], axis=0), color=c, alpha=.16, lw=0)
            ax.plot(t, y.mean(0), color=c, lw=2, ls="-" if side == 0 else (0, (5, 1.5)), label=name)
        ax.set_title(LANE_UA[lane], fontsize=10.5); ax.set_xticks([0, .5, 1], ["0", "½", "1"]); ax.set_xlim(0, 1)
        ax.grid(axis="y", color=GRID, lw=.8)
    axes[0].set_ylabel("Положення фейдера"); fig.supxlabel("Частка довжини переходу", fontsize=11, color=INK2, y=-.06)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, .98), ncol=2, frameon=False)
    save(fig, "decisions")
    return {"lengths": {str(LENGTH_CHOICES[i]): float((actions[:, 2] == i).mean()) for i in range(3)},
            "shifts": {str(KEY_SHIFTS[i]): float((actions[:, 3] == i).mean()) for i in range(3)},
            "distinct_recipes": int(len(np.unique(actions[:, 2:], axis=0))), "pairs": int(len(actions))}


def architecture():
    fig, ax = canvas(7.4, 3.7, 13, 7)
    box(ax, .1, 5.2, 12.8, 1.2, "Браузер: вибір треків, програвач, план переходу, результати, сліпий тест", size=10)
    box(ax, .1, 3.0, 12.8, 1.2, "Сервер FastAPI: черга завдань, підготовка треків наперед, файли", size=10)
    low = [("Пошук і файли\nyt-dlp, ffmpeg", PALE, BLUE), ("Аналіз\nDemucs, Beat This!", PALE, BLUE),
           ("М1: порада\nнаступного треку", "#fef0e8", ORANGE), ("М2: агент\nдобирає рецепт", "#fef0e8", ORANGE),
           ("Рендер\nRubber Band, мікс", PALE, BLUE)]
    for k, (text, fc, ec) in enumerate(low):
        x = .1 + k * 2.625
        box(ax, x, .5, 2.3, 1.5, text, fc=fc, ec=ec, size=8)
        arrow(ax, (x + 1.15, 3.0), (x + 1.15, 2.0))
    arrow(ax, (5.9, 5.2), (5.9, 4.2)); arrow(ax, (7.1, 4.2), (7.1, 5.2))
    save(fig, "architecture")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    roc(); confusion(); importance(); methods(); curves(); tries(); architecture()
    facts = {"delta": parts(), "decisions": decisions()}
    (Path(__file__).parent / "facts_stage3.json").write_text(json.dumps(facts, indent=1), encoding="utf-8")
    print(json.dumps(facts, indent=1))
