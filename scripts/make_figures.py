"""Figures for paper/main.tex, drawn only from results/*.json."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = os.path.join(ROOT, "results")
F = os.path.join(ROOT, "paper", "figures")
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"   # validated categorical slots 1-3 (light)

plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def leakage():
    lk = json.load(open(os.path.join(R, "leakage.json")))
    order = [("row_random_2021/bow_2021_fixed", "Row-random, BoW LR"), ("row_random_2021/feat_gbdt", "Row-random, feat. GBDT"),
             ("grouped_by_body/bow_2021_fixed", "By body, BoW LR"), ("grouped_by_body/feat_gbdt", "By body, feat. GBDT")]
    fig, ax = plt.subplots(figsize=(3.05, 1.7))
    for i, (k, name) in enumerate(order):
        y = len(order) - 1 - i
        d, t = lk[k]["dev"]["macro_f1"], lk[k]["test"]["macro_f1"]
        ax.plot([t, d], [y, y], color="#b8b8b8", lw=2, solid_capstyle="round", zorder=1)
        ax.scatter([d], [y], s=26, color=S1, edgecolor="white", linewidth=1.2, zorder=3, label="dev" if i == 0 else None)
        ax.scatter([t], [y], s=26, color=S2, edgecolor="white", linewidth=1.2, zorder=3, label="test" if i == 0 else None)
        ax.text(max(d, t) + 0.015, y, f"+{d - t:.2f}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([n for _, n in order][::-1])
    ax.set_xlim(0.2, 0.8)
    ax.set_xlabel("macro-F1")
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.5, len(order) - 0.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False, fontsize=7,
              handletextpad=0.2, borderaxespad=0.0, columnspacing=1.0)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(F, "leakage.pdf"))
    fig.savefig(os.path.join(F, "leakage.png"), dpi=200)


def length():
    ea = json.load(open(os.path.join(R, "error_analysis_2021_bert.json")))
    keys = ["body_words_0_200", "body_words_200_350", "body_words_350_600", "body_words_600_1000000"]
    labels = ["<200", "200-350", "350-600", ">600"]
    ns = [ea[k]["n"] for k in keys]
    fig, ax = plt.subplots(figsize=(3.05, 1.75))
    x = range(len(keys))
    for cls, col in [("discuss", S3), ("agree", S1), ("disagree", S2)]:
        ys = [ea[k][f"f1_{cls}"] for k in keys]
        ax.plot(x, ys, color=col, lw=1.6, marker="o", ms=4.5, mec="white", mew=1.0)
        ax.text(len(keys) - 1 + 0.12, ys[-1], cls, va="center", fontsize=7.5, color=INK)
    ax.set_xticks(list(x))
    ax.set_xticklabels([f"{l}\n(n={n:,})" for l, n in zip(labels, ns)], fontsize=7)
    ax.set_xlim(-0.25, len(keys) - 1 + 0.75)
    ax.set_ylim(0.2, 0.9)
    ax.set_ylabel("F1 (2021 BERT)")
    ax.set_xlabel("body length (words)")
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(F, "length.pdf"))
    fig.savefig(os.path.join(F, "length.png"), dpi=200)


if __name__ == "__main__":
    os.makedirs(F, exist_ok=True)
    leakage()
    length()
    print("wrote paper/figures/leakage.pdf, length.pdf")
