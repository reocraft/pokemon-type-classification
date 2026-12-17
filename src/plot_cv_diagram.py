"""Draw the nested cross-validation diagram used in the presentation and report.

Outputs figures/nested_cv.png (slides) and figures/nested_cv.pdf (report).

Usage
    python src/plot_cv_diagram.py
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from common import ROOT

TRAIN = "#bcd4e6"   # training data
VAL = "#f2b134"     # inner validation fold
TEST = "#e4572e"    # outer test fold
INK = "#222222"
MUTED = "#666666"

FIG_DIR = ROOT / "figures"


def bar(ax, x, y, n, test=None, val=None, seg_w=0.9, h=0.5, label=None):
    """A row of n equal segments; one may be the test fold, one the validation fold."""
    for i in range(n):
        color = TEST if i == test else VAL if i == val else TRAIN
        ax.add_patch(Rectangle((x + i * seg_w, y), seg_w, h, facecolor=color,
                               edgecolor="white", linewidth=2))
        if i == test:
            ax.text(x + (i + 0.5) * seg_w, y + h / 2, "test", ha="center", va="center",
                    fontsize=10, color="white", fontweight="bold")
        elif i == val:
            ax.text(x + (i + 0.5) * seg_w, y + h / 2, "val", ha="center", va="center",
                    fontsize=10, color=INK, fontweight="bold")
    if label:
        ax.text(x - 0.15, y + h / 2, label, ha="right", va="center", fontsize=10, color=MUTED)


def box(ax, x, y, w, h, text, color="#f3f3f3"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor=color, edgecolor="#999999", linewidth=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=10.5, color=INK)


def arrow(ax, x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16,
                                 color=MUTED, linewidth=1.5))


def main():
    fig, ax = plt.subplots(figsize=(14, 7.4))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")

    ax.text(8, 8.65, "Nested cross-validation, grouped by evolution chain",
            ha="center", fontsize=17, fontweight="bold", color=INK)

    # ---- Left: outer loop --------------------------------------------------
    ax.text(0.3, 7.85, "Outer loop: 5 folds of all 1,025 Pokémon", fontsize=12.5,
            fontweight="bold", color=INK)
    seg = 0.96
    x0 = 1.5
    rows_y = [7.0, 6.25, 5.5, 4.75, 4.0]
    for k, y in enumerate(rows_y):
        bar(ax, x0, y, 5, test=k, seg_w=seg, h=0.55, label=f"fold {k}")
    # highlight fold 0, which the right side zooms into
    ax.add_patch(Rectangle((x0 - 0.06, rows_y[0] - 0.06), 5 * seg + 0.12, 0.67,
                           fill=False, edgecolor=INK, linewidth=1.8))
    ax.text(0.3, 3.0, "Each fold is the test set once, so every Pokémon\n"
                      "is predicted exactly once, by a model that never\n"
                      "saw it or its relatives. Results are pooled over\n"
                      "all 1,025 and reported as mean ± SD over folds.",
            fontsize=10.5, color=INK, va="center", linespacing=1.45)

    # zoom lines from fold 0's training part to the right panel
    ax.plot([x0 + 5 * seg + 0.06, 7.15], [rows_y[0] + 0.61, 8.15], color="#aaaaaa", lw=1, ls="--")
    ax.plot([x0 + 5 * seg + 0.06, 7.15], [rows_y[0] - 0.06, 1.25], color="#aaaaaa", lw=1, ls="--")
    ax.add_patch(FancyBboxPatch((7.15, 1.25), 8.65, 6.9, boxstyle="round,pad=0,rounding_size=0.2",
                                fill=False, edgecolor="#aaaaaa", linewidth=1, linestyle="--"))

    # ---- Right: inside one outer training set ------------------------------
    ax.text(7.45, 7.75, "Inside fold 0's training set (≈820 Pokémon): 4 inner folds",
            fontsize=12.5, fontweight="bold", color=INK)

    # random forest: 4 rotating inner splits
    ax.text(7.45, 7.15, "Random forest", fontsize=11.5, fontweight="bold", color=INK)
    iw = 0.8
    for j, y in enumerate([6.45, 5.85, 5.25, 4.65]):
        bar(ax, 8.55, y, 4, val=j, seg_w=iw, h=0.45, label=f"split {j}")
    ax.text(7.45, 3.95, "Grid search: 54 settings, each trained on 3\n"
                        "inner folds and scored on the 4th (macro-AP).\n"
                        "Threshold: from out-of-fold predictions.",
            fontsize=10, color=INK, va="center", linespacing=1.4)

    # CNN: inner fold 0 is the validation set
    ax.text(12.35, 7.15, "CNN", fontsize=11.5, fontweight="bold", color=INK)
    bar(ax, 12.45, 6.45, 4, val=0, seg_w=iw, h=0.45)
    ax.text(12.35, 5.45, "Inner fold 0 = validation set.\n"
                         "Early stopping: keep the epoch\n"
                         "with the best validation\n"
                         "macro-AP. Threshold: chosen\n"
                         "on the same validation set.",
            fontsize=10, color=INK, va="center", linespacing=1.4)

    # flow: choose (inner folds only) -> final model -> test once
    box(ax, 7.45, 2.55, 8.15, 0.6, "Pick settings / epoch and threshold, using the inner folds only")
    arrow(ax, 8.7, 3.5, 8.7, 3.15)
    arrow(ax, 13.6, 4.6, 13.6, 3.15)
    box(ax, 7.45, 1.4, 3.85, 0.75, "Final model\n(RF: refit on all ≈820 Pokémon)")
    box(ax, 11.75, 1.4, 3.85, 0.75, "Score once on the outer test fold", color="#fbd9cf")
    arrow(ax, 9.375, 2.55, 9.375, 2.15)
    arrow(ax, 11.3, 1.775, 11.75, 1.775)

    # ---- Legend and footnote -----------------------------------------------
    for i, (color, name) in enumerate([(TRAIN, "training"), (VAL, "inner validation"),
                                       (TEST, "outer test")]):
        lx = 0.3 + [0, 1.75, 4.25][i]
        ax.add_patch(Rectangle((lx, 1.62), 0.35, 0.3, facecolor=color, edgecolor="none"))
        ax.text(lx + 0.45, 1.77, name, va="center", fontsize=10, color=INK)

    ax.text(8, 0.55, "Every split keeps evolution families together (Charmander, Charmeleon and "
                     "Charizard are always in the same fold),\nso a model cannot score well by "
                     "recognizing relatives. Inner folds are also stratified by primary type.",
            ha="center", va="center", fontsize=10.5, color=MUTED, linespacing=1.45)

    FIG_DIR.mkdir(exist_ok=True)
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"nested_cv.{ext}", dpi=200, bbox_inches="tight", facecolor="white")
    print(f"saved {FIG_DIR / 'nested_cv.png'} and .pdf")


if __name__ == "__main__":
    main()
