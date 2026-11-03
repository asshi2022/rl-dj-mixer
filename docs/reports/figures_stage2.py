"""Figures and numbers of report 2.  Run from the project root, once the data is collected:
python docs/reports/figures_stage2.py"""
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import ScalarFormatter

from figures_stage1 import AXIS, BLUE, GRID, INK, INK2, ORANGE, PALE, ROOT, arrow, box, canvas

sys.path.insert(0, str(ROOT))
from highlights_detector.ml.store import ML_ROOT, StoredTrack  # noqa: E402
from highlights_detector.rl_dj.keys import camelot_distance  # noqa: E402
from highlights_detector.rl_dj.reward import PENALTIES, WEIGHTS  # noqa: E402

DATA = Path(os.environ.get("ML_DATA", ML_ROOT))  # the pilot copy serves to try the layout
OUT = Path(__file__).parent / "figures" / "stage2"
SEQ = LinearSegmentedColormap.from_list("blue", ["#f3f6fa", "#b6d5f8", "#519ced", "#257de0", "#0f4a96"])
DIV = LinearSegmentedColormap.from_list("div", ["#b8480d", "#f47230", "#f0efec", "#519ced", "#0f4a96"])
GENRE = {"Electronic": "Електронна", "Hip-Hop": "Хіп-хоп", "Pop": "Поп"}
SPLIT = {"train": "навчальна", "val": "валідаційна", "test": "тестова"}
PART_UA = {"harmonic_clash_penalty": "дисонанс", "camelot_score": "сумісність тональностей",
           "energy_score": "плавність енергії", "spectral_score": "плавність спектра",
           "loudness_score": "плавність гучності", "dip_penalty": "провал гучності",
           "vocal_overlap_penalty": "накладання вокалів", "bass_overlap_penalty": "накладання басів",
           "highlight_bonus": "вдала точка входу", "intent_bonus": "піднесення на вході B",
           "exit_score": "вдала точка виходу", "key_shift_cost": "зсув тональності"}
facts: dict = {}


def save(fig, name):
    for ax in fig.axes:  # decimal commas
        for axis in (ax.xaxis, ax.yaxis):
            if isinstance(axis.get_major_formatter(), ScalarFormatter):
                axis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
    fig.savefig(OUT / f"{name}.png", facecolor="white")
    plt.close(fig)


def load():
    index = pd.read_csv(DATA / "index.csv")
    rejected = pd.read_csv(DATA / "rejected.csv")
    genre = pd.read_csv(ROOT / "data" / "fma" / "manifest.csv").set_index("track_id").genre_top
    rejected["genre_top"] = rejected.track_id.map(genre)
    pairs = {s: dict(np.load(DATA / f"pairs_{s}.npz")) for s in SPLIT}
    return index, rejected, pairs


def hist(ax, values, bins, name):
    ax.hist(values, bins=bins, color=BLUE, edgecolor="white", linewidth=1)
    med = float(np.median(values))
    ax.axvline(med, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(med, 1.02, f"медіана {med:.0f}", transform=ax.get_xaxis_transform(), ha="center", fontsize=9.5)
    ax.set_xlabel(name); ax.grid(axis="y", color=GRID, lw=.8)


def distributions(index, rejected):
    fig, ax = plt.subplots(1, 3, figsize=(7.6, 2.7))
    hist(ax[0], index.bpm, np.arange(60, 201, 10), "Темп, BPM")
    hist(ax[1], index.duration / 60, np.arange(2, 7.01, .5), "Тривалість, хв")
    ax[1].texts[0].set_text(f"медіана {np.median(index.duration) / 60:.1f}".replace(".", ","))
    hist(ax[2], index.n_bars, np.arange(0, 301, 20), "Кількість тактів")
    ax[0].set_ylabel("Треків")
    fig.tight_layout(w_pad=1.5)
    save(fig, "distributions")
    facts.update(tracks=len(index), rejected=len(rejected), artists=int(index.artist.nunique()),
                 bpm_median=float(index.bpm.median()), bpm_q=[float(v) for v in index.bpm.quantile([.1, .9])],
                 duration_median=float(index.duration.median()), bars_median=float(index.n_bars.median()),
                 split={s: int((index.split == s).sum()) for s in SPLIT},
                 split_artists={s: int(index[index.split == s].artist.nunique()) for s in SPLIT},
                 genres={g: int((index.genre_top == g).sum()) for g in GENRE},
                 rejected_share={g: float((rejected.genre_top == g).sum() / ((rejected.genre_top == g).sum() + (index.genre_top == g).sum())) for g in GENRE},
                 reasons=rejected.reason.value_counts().to_dict(),
                 exits_mean=float(index.n_exits.mean()), entries_mean=float(index.n_entries.mean()))


def splits(index):
    share = pd.crosstab(index.split, index.genre_top, normalize="index").reindex(index=list(SPLIT), columns=list(GENRE), fill_value=0.0)
    fig, ax = plt.subplots(figsize=(7.4, 2.5))
    colors, left = [BLUE, ORANGE, "#8a94a3"], np.zeros(3)
    for (g, name), c in zip(GENRE.items(), colors):
        ax.barh(range(3), share[g], left=left, color=c, height=.6, edgecolor="white", lw=2, label=name)
        for k, v in enumerate(share[g]):
            ax.text(left[k] + v / 2, k, f"{v:.0%}", ha="center", va="center", color="white", fontsize=10, weight="bold")
        left += share[g].to_numpy()
    ax.set_yticks(range(3), [f"{SPLIT[s]} ({(index.split == s).sum()})" for s in SPLIT]); ax.invert_yaxis()
    ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3, frameon=False)
    save(fig, "splits")
    facts["genre_share"] = {s: {g: float(share.loc[s, g]) for g in GENRE} for s in SPLIT}


def keys(index):
    count = index.camelot.value_counts()
    fig, ax = plt.subplots(figsize=(7.4, 2.8))
    x = np.arange(1, 13)
    for mode, dx, c, name in (("A", -.2, BLUE, "мінор (A)"), ("B", .2, ORANGE, "мажор (B)")):
        ax.bar(x + dx, [count.get(f"{n}{mode}", 0) for n in x], width=.37, color=c, label=name)
    ax.set_xticks(x); ax.set_xlabel("Номер на колесі Camelot"); ax.set_ylabel("Треків")
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2, frameon=False)
    save(fig, "keys")
    facts.update(minor_share=float(index.camelot.str.endswith("A").mean()),
                 key_top=[[k, int(v)] for k, v in count.head(3).items()], keys_used=int(len(count)))


def rewards(pairs):
    r = pairs["train"]["metrics"][:, :, -1]
    best = np.nanmax(r, axis=1)
    cut = float(np.median(best))
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    bins = np.linspace(np.nanpercentile(r, .2), np.nanmax(r), 46)
    for v, c, name in ((r[np.isfinite(r)], BLUE, "усі випадкові рецепти"), (best, ORANGE, "найкращий рецепт пари")):
        ax.hist(v, bins=bins, density=True, histtype="stepfilled", color=c, alpha=.22)
        ax.hist(v, bins=bins, density=True, histtype="step", color=c, lw=1.8, label=name)
    ax.axvline(cut, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(cut - .06, .62, f"поріг мітки\n{cut:.2f}".replace(".", ","), transform=ax.get_xaxis_transform(), va="top",
            ha="right", fontsize=10, bbox=dict(fc="white", ec="none", pad=2, alpha=.85))
    ax.set_xlabel("Винагорода"); ax.set_ylabel("Частка (густина)"); ax.grid(axis="y", color=GRID, lw=.8)
    ax.legend(loc="upper left", frameon=False)
    save(fig, "rewards")
    half = r.shape[1] // 2
    ok = np.isfinite(r).all(axis=1)
    inside, total = np.nanvar(r, axis=1).mean(), np.nanvar(r)
    facts.update(
        reward_mean=float(np.nanmean(r)), reward_std=float(np.nanstd(r)), best_mean=float(best.mean()),
        label_cut=cut, failed_renders=float(np.isnan(r).mean()), features=int(pairs["train"]["x"].shape[-1]),
        half_correlation=float(np.corrcoef(r[ok, :half].max(1), r[ok, half:].max(1))[0, 1]),
        within_pair_share=float(inside / total), pairs={s: len(pairs[s]["pairs"]) for s in SPLIT},
        renders=int(sum(pairs[s]["metrics"].shape[0] * (pairs[s]["metrics"].shape[1] + 2) for s in SPLIT)),
        positive={s: float((np.nanmax(pairs[s]["metrics"][:, :, -1], axis=1) > cut).mean()) for s in SPLIT},
        beatmatched=float(pairs["train"]["x"][:, 0, list(pairs["train"]["names"]).index("beatmatched")].mean()))


def components(pairs):
    """How each weighted component moves the reward: spread and correlation with it."""
    m = pairs["train"]["metrics"].reshape(-1, 13)
    names = [str(n) for n in pairs["train"]["metric_names"]]
    d = pd.DataFrame(m, columns=names).dropna()
    parts = [n for n in names if n in PART_UA]
    spread = {n: float(d[n].std() * WEIGHTS[n]) for n in parts}
    order = sorted(parts, key=lambda n: -spread[n])
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    y = np.arange(len(order))
    ax.barh(y, [spread[n] for n in order], color=[ORANGE if n in PENALTIES else BLUE for n in order], height=.62)
    for k, n in enumerate(order):
        ax.text(spread[n] + .01, k, f"{spread[n]:.2f}".replace(".", ","), va="center", fontsize=9.5, color=INK2)
    ax.set_yticks(y, [PART_UA[n] for n in order], color=INK); ax.invert_yaxis(); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Стандартне відхилення складової, помножене на її вагу, балів"); ax.grid(axis="x", color=GRID, lw=.8)
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in (BLUE, ORANGE)], ["корисна ознака", "штраф"],
              loc="lower right", frameon=False)
    save(fig, "components")
    facts["spread"] = {n: spread[n] for n in order}
    facts["component_correlation"] = {n: float(d[n].corr(d.final_reward)) for n in order}


def key_tempo_heatmap(pairs):
    """Median best reward by distance of keys and by tempo gap of the pair."""
    d = pairs["train"]
    names = [str(n) for n in d["names"]]
    x = d["x"][:, 0]
    best = np.nanmax(d["metrics"][:, :, -1], axis=1)
    key = np.round(x[:, names.index("key_distance_+0")] * 6).astype(int)
    gap = np.digitize(x[:, names.index("tempo_gap")] / 10, [.02, .05, .08, .16])
    labels = ["до 2 %", "2–5 %", "5–8 %", "8–16 %", "понад 16 %"]
    rows = sorted(set(key))
    table, count = np.full((len(rows), 5), np.nan), np.zeros((len(rows), 5), int)
    for i, k in enumerate(rows):
        for j in range(5):
            v = best[(key == k) & (gap == j)]
            count[i, j] = len(v)
            if len(v) >= 5:
                table[i, j] = np.median(v)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    im = ax.pcolormesh(np.ma.masked_invalid(table), cmap=SEQ, edgecolors="white", lw=1.5)
    mid = np.nanmean([np.nanmin(table), np.nanmax(table)]) if np.isfinite(table).any() else 0
    for i in range(len(rows)):
        for j in range(5):
            t = "–" if np.isnan(table[i, j]) else f"{table[i, j]:.1f}".replace(".", ",")
            ax.text(j + .5, i + .5, t, ha="center", va="center", fontsize=10,
                    color="white" if np.isfinite(table[i, j]) and table[i, j] > mid else INK)
    ax.set_xticks(np.arange(5) + .5, labels); ax.set_yticks(np.arange(len(rows)) + .5, rows); ax.invert_yaxis()
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel("Різниця темпів"); ax.set_ylabel("Відстань тональностей")
    c = fig.colorbar(im, ax=ax, pad=.02); c.outline.set_visible(False); c.set_label("Медіана найкращої винагороди", color=INK2)
    save(fig, "key_tempo")
    facts["key_tempo"] = {"rows": [int(k) for k in rows], "table": np.where(np.isnan(table), None, np.round(table, 2)).tolist(),
                          "count": count.tolist()}


FEATURE_UA = {"tempo_gap": "різниця темпів", "beatmatched": "темпи сумісні", "key_score_best": "найкраща сумісність тон.",
              "loudness_gap": "різниця гучності", "prescore": "попередня оцінка", "exit_score": "оцінка виходу",
              "entry_score": "оцінка входу", "exit_position": "позиція виходу", "entry_position": "позиція входу",
              "a_vocal_0_4": "вокал A, такти 0–4", "a_bass_0_4": "бас A, такти 0–4", "a_drums_0_4": "ударні A, такти 0–4",
              "b_vocal_-4_0": "вокал B, такти −4–0", "b_bass_-4_0": "бас B, такти −4–0", "b_drums_-4_0": "ударні B, такти −4–0"}


def correlations(pairs):
    d = pairs["train"]
    names = [str(n) for n in d["names"]]
    x = pd.DataFrame(d["x"][:, 0], columns=names)[list(FEATURE_UA)]
    x["reward"] = np.nanmax(d["metrics"][:, :, -1], axis=1)
    c = x.corr(method="spearman").to_numpy(copy=True)
    labels = [*FEATURE_UA.values(), "НАЙКРАЩА ВИНАГОРОДА"]
    c[np.triu_indices(len(c), 1)] = np.nan
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = ax.pcolormesh(np.ma.masked_invalid(c), cmap=DIV, norm=TwoSlopeNorm(0, -1, 1), edgecolors="white", lw=1)
    for i in range(len(c)):
        for j in range(i):
            if abs(c[i, j]) >= .1:
                ax.text(j + .5, i + .5, f"{c[i, j]:.1f}".replace(".", ",").replace("-", "−"), ha="center", va="center",
                        fontsize=8, color="white" if abs(c[i, j]) > .55 else INK)
    ax.set_xticks(np.arange(len(c)) + .5, labels, rotation=90, fontsize=8.5); ax.set_yticks(np.arange(len(c)) + .5, labels, fontsize=8.5)
    ax.invert_yaxis(); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    b = fig.colorbar(im, ax=ax, pad=.02, shrink=.7); b.outline.set_visible(False); b.set_label("Кореляція Спірмена", color=INK2)
    save(fig, "correlations")
    last = pd.Series(c[-1, :-1], index=list(FEATURE_UA)).sort_values(key=abs, ascending=False)
    facts["reward_correlation"] = {k: float(v) for k, v in last.items()}


def preparation():
    fig, ax = canvas(7.4, 3.3, 13, 6.4)
    top = [("FMA", "1857 треків"), ("Відбір", "500 треків,\nдо 3 на виконавця"), ("Demucs", "4 стеми"), ("Аналіз", "долі, такти, темп,\nтональність, точки")]
    low = [("Перевірка", "сталий темп,\nточки переходу"), ("Вікна", "кінець і початок\nтреку, 22 кГц"), ("Ознаки", "56 чисел\nна варіант точок"), ("Журнал", "30 рецептів на пару\nз винагородою")]
    for row, y in ((top, 3.8), (low, .5)):
        for k, (head, text) in enumerate(row):
            x = .1 + k * 3.3
            ax.add_patch(plt.Rectangle((x, y), 2.75, 2.1, fc=PALE, ec=BLUE, lw=1.2))
            ax.text(x + 1.375, y + 1.6, head, ha="center", va="center", weight="bold", fontsize=10.5)
            ax.text(x + 1.375, y + .7, text, ha="center", va="center", fontsize=9, linespacing=1.3)
            if k < 3: arrow(ax, (x + 2.75, y + 1.05), (x + 3.3, y + 1.05))
    ax.plot([11.375, 11.375, 1.475], [3.8, 3.2, 3.2], color=INK2, lw=1.4); arrow(ax, (1.475, 3.22), (1.475, 2.6))
    save(fig, "preparation")


def network():
    fig, ax = canvas(7.4, 3.9, 13, 7)
    box(ax, .1, 4.9, 2.9, 1.5, "Ознаки варіантів\nдо 4 × 56", size=9.5)
    box(ax, 3.9, 4.9, 3.3, 1.5, "Спільна основа\n128 → 128, tanh", size=9.5, weight="bold")
    box(ax, 8.3, 5.2, 4.6, 1.0, "вибір точок виходу і входу", size=9.5, fc="#fef0e8", ec=ORANGE)
    arrow(ax, (3.0, 5.65), (3.9, 5.65)); arrow(ax, (7.2, 5.7), (8.3, 5.7))
    ax.text(5.55, 4.45, "представлення обраного варіанта", ha="center", va="top", fontsize=9.5)
    heads = ["довжина\n3 класи", "зсув тону\n3 класи", "початок фейду\n8 стемів × 8", "кінець фейду\n8 стемів × 8", "еквалайзер\n8 × 3 смуги × 5"]
    ax.plot([1.25, 11.75], [3.0, 3.0], color=INK2, lw=1.4); ax.plot([5.55, 5.55], [3.0, 3.75], color=INK2, lw=1.4)
    for k, h in enumerate(heads):
        x = .1 + k * 2.625
        box(ax, x, .7, 2.3, 1.5, h, size=9, fc="#fef0e8", ec=ORANGE)
        arrow(ax, (x + 1.15, 3.0), (x + 1.15, 2.2))
    arrow(ax, (7.65, 1.0), (7.975, 1.0))
    ax.text(7.8, .45, "кінець залежить від початку", ha="center", va="top", fontsize=9)
    save(fig, "network")


def training():
    fig, ax = canvas(7.4, 3.4, 13, 6.4)
    box(ax, .1, 4.0, 3.3, 1.8, "Журнал винагород\n2000 пар × 30\nвипадкових рецептів", size=9.5)
    box(ax, 4.8, 4.0, 3.3, 1.8, "1. Критик\nвчиться передбачати\nвинагороду", size=9.5, fc="#fef0e8", ec=ORANGE)
    box(ax, 9.5, 4.0, 3.4, 1.8, "2. Агент\nвчиться на мільйонах\nуявних рецептів", size=9.5, fc="#fef0e8", ec=ORANGE)
    box(ax, 4.8, .5, 3.3, 1.7, "3. Рендер\n400 нових пар × 4\nрецепти агента", size=9.5)
    box(ax, 9.5, .5, 3.4, 1.7, "Валідація\nпісля кожного кола", size=9.5, fc="white", ec=AXIS)
    box(ax, .1, .5, 3.3, 1.7, "Один тест\nна нових виконавцях", size=9.5, fc="white", ec=AXIS)
    arrow(ax, (3.4, 4.9), (4.8, 4.9)); arrow(ax, (8.1, 5.2), (9.5, 5.2)); arrow(ax, (9.5, 4.6), (8.1, 4.6))
    ax.text(8.8, 5.45, "оцінки", ha="center", fontsize=9); ax.text(8.8, 4.15, "рецепти", ha="center", fontsize=9)
    arrow(ax, (9.9, 4.0), (7.7, 2.2)); arrow(ax, (5.2, 2.2), (3.0, 4.0))
    ax.text(3.75, 2.85, "справжні\nбали", ha="right", va="center", fontsize=9)
    arrow(ax, (11.6, 4.0), (11.6, 2.2))
    ax.plot([11.2, 11.2, 1.75], [.5, .12, .12], color=INK2, lw=1.4); arrow(ax, (1.75, .1), (1.75, .5))
    save(fig, "training")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    index, rejected, pairs = load()
    distributions(index, rejected); splits(index); keys(index); rewards(pairs); components(pairs)
    key_tempo_heatmap(pairs); correlations(pairs); preparation(); network(); training()
    (Path(__file__).parent / "facts_stage2.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(facts, ensure_ascii=False)[:3000])
