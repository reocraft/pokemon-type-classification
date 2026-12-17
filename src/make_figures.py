"""Make every figure and summary table for the presentation and report.

Reads only the saved outputs in results/ (and data/ for images and evolution
chains); nothing is retrained. Run after baselines.py, train_rf.py and
train_cnn.py.

Outputs
    figures/<name>.png (slides, 200 dpi) and figures/<name>.pdf (report)
        fig1_types              type frequencies (primary / secondary type)
        fig2_model_comparison   macro-F1 of every model, with each fold's value
        fig3_paired_folds       RF vs CNN in each outer fold (paired comparison)
        fig4_per_type_heatmap   per-type F1 for every model
        fig5_color_dependence   per-type F1 of the CNN with and without color
        fig6_group_importance   RF grouped permutation importance
        fig7_threshold_curves   second-type threshold choice, RF and CNN
        fig8_cnn_training       CNN training loss and validation macro-AP per epoch
        fig9_examples           confident correct and wrong CNN predictions
        fig10_confusion         which type the CNN predicts first, per true type
        fig11_hog_example       what HOG features look like
        nested_cv               the evaluation design (plot_cv_diagram.py)
    figures/tables/<name>.csv and .md
        main_results, per_fold_macro_f1, per_type_f1, selected_settings,
        group_importance, dataset_summary, paired_bootstrap

Usage
    python src/make_figures.py
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
from sklearn.metrics import f1_score

import plot_cv_diagram
from common import DATA, IMAGES, RESULTS, ROOT, SEED, TYPES, load_metadata

FIG_DIR = ROOT / "figures"
TAB_DIR = FIG_DIR / "tables"

# ---- Colors: one per model family, fixed across every figure ---------------
# Validated categorical slots (blue, orange, aqua: pass all-pairs CVD checks).
RF = "#257de0"         # random forest (full)
CNN = "#f47230"        # CNN trained on color
CNN_GRAY = "#00b894"   # CNN trained on grayscale
BASE = "#b5b5b5"       # baselines
INK = "#191919"
MUTED = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BLUE_RAMP = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]

# Saved result folders, in display order (weakest to strongest in each family)
MODELS = {
    "rf_grayscale": "RF grayscale",
    "rf_color_only": "RF color only",
    "rf_full": "RF full",
    "cnn_grayscale": "CNN grayscale",
    "cnn_color": "CNN color",
}
GRAY_TEST = "CNN color, gray test"   # color-trained CNN scored on grayscale images


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlecolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  figures/{name}.png")


def save_table(df, name, index=False):
    df.to_csv(TAB_DIR / f"{name}.csv", index=index)
    (TAB_DIR / f"{name}.md").write_text(df.to_markdown(index=index, floatfmt=".3f") + "\n")
    print(f"  figures/tables/{name}.csv")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_metrics():
    return {m: json.loads((RESULTS / m / "metrics.json").read_text()) for m in MODELS}


def load_per_type():
    pt = {MODELS[m]: pd.read_csv(RESULTS / m / "per_type.csv").set_index("type") for m in MODELS}
    pt[GRAY_TEST] = pd.read_csv(RESULTS / "cnn_color" / "per_type_on_gray.csv").set_index("type")
    return pt


def to_matrix(strings):
    Y = np.zeros((len(strings), len(TYPES)), dtype=int)
    for i, s in enumerate(strings):
        for t in str(s).split("/"):
            Y[i, TYPES.index(t)] = 1
    return Y


def load_predictions():
    """True and predicted label matrices per model, rows aligned by Pokémon id."""
    preds = {}
    for m in MODELS:
        p = pd.read_csv(RESULTS / m / "predictions.csv").sort_values("id").reset_index(drop=True)
        preds[m] = p
    return preds


def fold_values(metrics, model, key="macro_f1"):
    return [r[key] for r in metrics[model]["per_fold"]]


def gray_test_folds(metrics):
    return [r["on_gray_macro_f1"] for r in metrics["cnn_color"]["per_fold"]]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def table_main(metrics, baselines):
    rows = []
    for name, key in [("Prevalence baseline", "prevalence"), ("Random baseline", "random")]:
        b = baselines[key]
        rows.append({"model": name, "micro_f1": b["micro_f1"], "macro_f1": b["macro_f1"],
                     "macro_f1_fold_mean": np.nan, "macro_f1_fold_sd": np.nan,
                     "macro_ap_fold_mean": np.nan, "macro_ap_fold_sd": np.nan,
                     "exact_match": b["exact_match"], "at_least_one_correct": b["at_least_one_correct"]})
    for m, label in MODELS.items():
        x = metrics[m]
        rows.append({"model": label, "micro_f1": x["pooled"]["micro_f1"], "macro_f1": x["pooled"]["macro_f1"],
                     "macro_f1_fold_mean": x["fold_mean"]["macro_f1"], "macro_f1_fold_sd": x["fold_sd"]["macro_f1"],
                     "macro_ap_fold_mean": x["fold_mean"]["macro_ap"], "macro_ap_fold_sd": x["fold_sd"]["macro_ap"],
                     "exact_match": x["pooled"]["exact_match"],
                     "at_least_one_correct": x["pooled"]["at_least_one_correct"]})
    g = metrics["cnn_color"]["color_model_on_gray_images"]
    gf = gray_test_folds(metrics)
    rows.append({"model": GRAY_TEST, "micro_f1": g["micro_f1"], "macro_f1": g["macro_f1"],
                 "macro_f1_fold_mean": np.mean(gf), "macro_f1_fold_sd": np.std(gf, ddof=1),
                 "macro_ap_fold_mean": np.nan, "macro_ap_fold_sd": np.nan,
                 "exact_match": g["exact_match"], "at_least_one_correct": g["at_least_one_correct"]})
    df = pd.DataFrame(rows)
    save_table(df, "main_results")
    return df


def table_per_fold(metrics):
    df = pd.DataFrame({label: fold_values(metrics, m) for m, label in MODELS.items()})
    df[GRAY_TEST] = gray_test_folds(metrics)
    df.index.name = "outer_fold"
    df["CNN color - RF full"] = df["CNN color"] - df["RF full"]
    save_table(df, "per_fold_macro_f1", index=True)
    return df


def table_per_type(per_type):
    order = ["RF color only", "RF full", "RF grayscale", "CNN color", "CNN grayscale", GRAY_TEST]
    df = pd.DataFrame({k: per_type[k]["f1"] for k in order})
    df.insert(0, "n", per_type["CNN color"]["support"])
    df = df.loc[TYPES].sort_values("CNN color", ascending=False)
    df.index.name = "type"
    save_table(df, "per_type_f1", index=True)
    return df


def table_settings(metrics):
    rows = []
    for m in ["rf_full", "rf_grayscale", "rf_color_only"]:
        for r in metrics[m]["per_fold"]:
            p = r["best_params"]
            rows.append({"model": MODELS[m], "outer_fold": r["outer_fold"],
                         "hog_pca": p.get("pre__hog_pca__n_components", "-"),
                         "max_depth": p["rf__max_depth"] if p["rf__max_depth"] is not None else "None",
                         "max_features": p["rf__max_features"],
                         "min_samples_leaf": p["rf__min_samples_leaf"],
                         "best_epoch": "-", "threshold": r["second_thresh"],
                         "inner_or_val_macro_ap": r["inner_cv_macro_ap"], "test_macro_f1": r["macro_f1"]})
    for m in ["cnn_color", "cnn_grayscale"]:
        for r in metrics[m]["per_fold"]:
            rows.append({"model": MODELS[m], "outer_fold": r["outer_fold"], "hog_pca": "-",
                         "max_depth": "-", "max_features": "-", "min_samples_leaf": "-",
                         "best_epoch": r["best_epoch"], "threshold": r["second_thresh"],
                         "inner_or_val_macro_ap": r["val_macro_ap"], "test_macro_f1": r["macro_f1"]})
    df = pd.DataFrame(rows).astype({"hog_pca": str, "max_depth": str, "max_features": str,
                                    "min_samples_leaf": str, "best_epoch": str})
    save_table(df, "selected_settings")


def table_importance():
    parts = []
    for m in ["rf_full", "rf_grayscale"]:
        d = pd.read_csv(RESULTS / m / "group_importance.csv")
        parts.append(d.assign(model=MODELS[m]))
    df = pd.concat(parts)[["model", "group", "n_features", "macro_f1_drop_mean", "macro_f1_drop_std"]]
    save_table(df, "group_importance")
    return df


def table_dataset(meta):
    Y = to_matrix([f"{a}/{b}" if b else a for a, b in zip(meta["type1"], meta["type2"])])
    rows = [("Pokémon (species, default forms)", len(meta)),
            ("Evolution chains", meta["chain_id"].nunique()),
            ("Generations", meta["generation"].nunique()),
            ("Types", len(TYPES)),
            ("Share with two types", round((Y.sum(1) == 2).mean(), 3)),
            ("Most common type", f"{TYPES[Y.sum(0).argmax()]} ({Y.sum(0).max()})"),
            ("Least common type", f"{TYPES[Y.sum(0).argmin()]} ({Y.sum(0).min()})"),
            ("Largest evolution chain (species)", meta["chain_id"].value_counts().max())]
    df = pd.DataFrame(rows, columns=["quantity", "value"]).astype({"value": str})
    save_table(df, "dataset_summary")


def table_bootstrap(preds, meta, n_boot=2000):
    """Paired difference in macro-F1, with a bootstrap over evolution chains.

    Both models predicted the same Pokémon, so the difference is computed on
    the same resampled Pokémon each time. Whole chains are resampled together,
    matching the grouped design.
    """
    Y = to_matrix(preds["rf_full"]["true"])
    P = {m: to_matrix(preds[m]["pred"]) for m in MODELS}
    chains = meta.set_index("id").loc[preds["rf_full"]["id"], "chain_id"].to_numpy()
    uniq = np.unique(chains)
    members = {c: np.flatnonzero(chains == c) for c in uniq}
    rng = np.random.default_rng(SEED)
    samples = [np.concatenate([members[c] for c in rng.choice(uniq, len(uniq))]) for _ in range(n_boot)]

    comparisons = [
        ("CNN color", "RF full", "deep learning vs. features, with color"),
        ("CNN grayscale", "RF grayscale", "deep learning vs. features, without color"),
        ("CNN grayscale", "RF full", "grayscale CNN vs. full RF"),
        ("RF full", "RF grayscale", "effect of color, RF"),
        ("CNN color", "CNN grayscale", "effect of color, CNN"),
        ("RF full", "RF color only", "what non-color features add to the RF"),
    ]
    label_to_key = {v: k for k, v in MODELS.items()}
    rows = []
    for a, b, meaning in comparisons:
        pa, pb = P[label_to_key[a]], P[label_to_key[b]]
        point = (f1_score(Y, pa, average="macro", zero_division=0)
                 - f1_score(Y, pb, average="macro", zero_division=0))
        diffs = np.array([f1_score(Y[s], pa[s], average="macro", zero_division=0)
                          - f1_score(Y[s], pb[s], average="macro", zero_division=0) for s in samples])
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append({"comparison": f"{a} − {b}", "meaning": meaning, "macro_f1_difference": point,
                     "ci95_low": lo, "ci95_high": hi, "share_of_resamples_above_0": (diffs > 0).mean()})
    df = pd.DataFrame(rows)
    save_table(df, "paired_bootstrap")
    return df


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def fig_types(meta):
    primary = meta["type1"].value_counts().reindex(TYPES, fill_value=0)
    secondary = meta.loc[meta["type2"] != "", "type2"].value_counts().reindex(TYPES, fill_value=0)
    order = (primary + secondary).sort_values().index
    fig, ax = plt.subplots(figsize=(7, 6))
    y = np.arange(len(order))
    ax.barh(y, primary[order], height=0.62, color="#257de0", label="primary type")
    ax.barh(y, secondary[order], left=primary[order] + 1.2, height=0.62, color="#84b9f3",
            label="secondary type")
    for yi, t in zip(y, order):
        ax.text(primary[t] + secondary[t] + 3, yi, f"{primary[t] + secondary[t]}",
                va="center", fontsize=9, color=MUTED)
    ax.set_yticks(y, [t.capitalize() for t in order])
    ax.set_xlabel("number of Pokémon")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title(f"Type frequencies (n = {len(meta):,}; {(meta['type2'] != '').mean():.0%} have two types)")
    save(fig, "fig1_types")


def fig_model_comparison(metrics, baselines):
    rows = [("Prevalence baseline", baselines["prevalence"]["macro_f1"], None, BASE),
            ("Random baseline", baselines["random"]["macro_f1"], None, BASE)]
    for m in ["rf_grayscale", "rf_color_only", "rf_full"]:
        rows.append((MODELS[m], metrics[m]["pooled"]["macro_f1"], fold_values(metrics, m), RF))
    rows.append((GRAY_TEST, metrics["cnn_color"]["color_model_on_gray_images"]["macro_f1"],
                 gray_test_folds(metrics), CNN))
    rows.append(("CNN grayscale", metrics["cnn_grayscale"]["pooled"]["macro_f1"],
                 fold_values(metrics, "cnn_grayscale"), CNN_GRAY))
    rows.append(("CNN color", metrics["cnn_color"]["pooled"]["macro_f1"],
                 fold_values(metrics, "cnn_color"), CNN))

    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, (label, value, folds, color) in enumerate(rows):
        hatch = "////" if label == GRAY_TEST else None
        ax.barh(i, value, height=0.6, color="white" if hatch else color, edgecolor=color if hatch else "none",
                hatch=hatch, linewidth=1.2)
        if folds:
            ax.scatter(folds, np.full(5, i) + np.linspace(-0.16, 0.16, 5), s=14, color=INK,
                       zorder=3, linewidths=0)
        ax.text(max([value] + (folds or [])) + 0.008, i, f"{value:.3f}", va="center", fontsize=10)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.set_xlim(0, 0.4)
    ax.set_xlabel("macro-F1 (bars: pooled over all 1,025 Pokémon; dots: each outer fold)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Patch(color=RF, label="random forest"), Patch(color=CNN, label="CNN (color)"),
                       Patch(color=CNN_GRAY, label="CNN (grayscale)"), Patch(color=BASE, label="baseline"),
                       Line2D([], [], marker="o", ls="", color=INK, markersize=4, label="one outer fold")],
              loc="lower right", fontsize=9)
    ax.set_title("Macro-F1 by model (nested CV)")
    save(fig, "fig2_model_comparison")


def fig_paired_folds(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.2), sharey=True)
    pairs = [("With color", "rf_full", "cnn_color", RF, CNN),
             ("Without color", "rf_grayscale", "cnn_grayscale", RF, CNN_GRAY)]
    for ax, (title, a, b, ca, cb) in zip(axes, pairs):
        va, vb = fold_values(metrics, a), fold_values(metrics, b)
        for x, y in zip(va, vb):
            ax.plot([0, 1], [x, y], color=AXIS, lw=1.5, zorder=1)
        # label fold ends, merging folds whose values are too close to read apart
        groups = []
        for k in np.argsort(vb):
            if groups and vb[k] - vb[groups[-1][-1]] < 0.008:
                groups[-1].append(k)
            else:
                groups.append([k])
        for g in groups:
            names = ", ".join(str(k) for k in sorted(g))
            ax.text(1.06, np.mean([vb[k] for k in g]), f"fold{'s' if len(g) > 1 else ''} {names}",
                    va="center", fontsize=8.5, color=MUTED)
        ax.scatter([0] * 5, va, s=60, color=ca, edgecolors="white", linewidths=2, zorder=2)
        ax.scatter([1] * 5, vb, s=60, color=cb, edgecolors="white", linewidths=2, zorder=2)
        wins = sum(y > x for x, y in zip(va, vb))
        ax.set_xticks([0, 1], [MODELS[a], MODELS[b]])
        ax.set_xlim(-0.3, 1.35)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{title}: CNN better in {wins}/5 folds", fontsize=11)
    axes[0].set_ylabel("test macro-F1")
    fig.suptitle("Paired comparison: same test Pokémon in each fold", x=0.02, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig3_paired_folds")


def fig_per_type_heatmap(pt):
    order = ["RF color only", "RF full", "RF grayscale", "CNN color", "CNN grayscale", GRAY_TEST]
    data = pt[order]
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(7.4, 7.6))
    im = ax.imshow(data.to_numpy(), cmap=cmap, vmin=0, vmax=0.7, aspect="auto")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                    color="white" if v > 0.42 else INK)
    ax.set_xticks(range(len(order)), [o.replace(", ", ",\n") for o in order], fontsize=9)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(data)), [f"{t.capitalize()} ({n})" for t, n in zip(data.index, pt["n"])])
    ax.axvline(2.5, color="white", lw=4)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("F1")
    cb.outline.set_visible(False)
    ax.set_title("Per-type F1 (types sorted by CNN color; n = Pokémon with that type)", pad=40)
    save(fig, "fig4_per_type_heatmap")


def fig_color_dependence(pt):
    cols = ["CNN color", GRAY_TEST, "CNN grayscale"]
    d = pt[cols].copy()
    d = d.assign(drop=d["CNN color"] - d[GRAY_TEST]).sort_values("drop", ascending=False)
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    y = np.arange(len(d))
    lo, hi = d[cols].min(axis=1), d[cols].max(axis=1)
    ax.hlines(y, lo, hi, color=AXIS, lw=1.5, zorder=1)
    ax.scatter(d["CNN grayscale"], y, s=55, color=CNN_GRAY, edgecolors="white", linewidths=2,
               zorder=2, label="CNN trained on grayscale")
    ax.scatter(d[GRAY_TEST], y, s=55, facecolors="white", edgecolors=CNN, linewidths=1.8,
               zorder=3, label="CNN trained on color, tested on grayscale")
    ax.scatter(d["CNN color"], y, s=55, color=CNN, edgecolors="white", linewidths=2, zorder=4,
               label="CNN trained and tested on color")
    ax.set_yticks(y, [t.capitalize() for t in d.index])
    ax.set_xlabel("F1")
    ax.set_xlim(-0.02, 0.72)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("How much each type depends on color\n(top: largest drop when color is removed)")
    ax.invert_yaxis()
    save(fig, "fig5_color_dependence")


def fig_group_importance(imp):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharex=True)
    for ax, model in zip(axes, ["RF full", "RF grayscale"]):
        d = imp[imp["model"] == model].sort_values("macro_f1_drop_mean")
        y = np.arange(len(d))
        ax.barh(y, d["macro_f1_drop_mean"], height=0.55, color=RF)
        ax.errorbar(d["macro_f1_drop_mean"], y, xerr=d["macro_f1_drop_std"], fmt="none",
                    ecolor=MUTED, elinewidth=1, capsize=3)
        ax.set_yticks(y, [f"{g} ({n:,})" for g, n in zip(d["group"], d["n_features"])])
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_title(model, fontsize=11)
    axes[0].set_xlabel("drop in macro-F1 when the group is shuffled")
    axes[1].set_xlabel("(bar: mean over 5 test folds; line: ± SD)")
    fig.suptitle("Feature-group importance in the random forest (number of features in brackets)",
                 x=0.02, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig6_group_importance")


def fig_threshold_curves(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, (m, color) in zip(axes, [("rf_full", RF), ("cnn_color", CNN)]):
        c = pd.read_csv(RESULTS / m / "threshold_curve.csv")
        for k, g in c.groupby("outer_fold"):
            ax.plot(g["second_thresh"], g["macro_f1"], color=color, lw=1.6, alpha=0.75)
            t = metrics[m]["per_fold"][k]["second_thresh"]
            v = g.loc[np.isclose(g["second_thresh"], t), "macro_f1"].iloc[0]
            ax.scatter([t], [v], s=40, color=color, edgecolors="white", linewidths=1.5, zorder=3)
        ax.set_title(MODELS[m], fontsize=11)
        ax.set_xlabel("threshold for adding the runner-up type")
    axes[0].set_ylabel("held-out macro-F1\n(inner folds, never the test fold)")
    fig.suptitle("Choosing the second-type threshold (one line per outer fold; dot = chosen)",
                 x=0.02, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig7_threshold_curves")


def fig_cnn_training(metrics):
    log = pd.read_csv(RESULTS / "cnn_color" / "training_log.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for k, g in log.groupby("outer_fold"):
        axes[0].plot(g["epoch"], g["train_loss"], color=CNN, lw=1.6, alpha=0.75)
        axes[1].plot(g["epoch"], g["val_macro_ap"], color=CNN, lw=1.6, alpha=0.75)
        best = metrics["cnn_color"]["per_fold"][k]["best_epoch"]
        b = g[g["epoch"] == best]
        axes[1].scatter(b["epoch"], b["val_macro_ap"], s=40, color=CNN, edgecolors="white",
                        linewidths=1.5, zorder=3)
    axes[0].set_title("Training loss keeps falling", fontsize=11)
    axes[1].set_title("Validation macro-AP levels off (dot = kept epoch)", fontsize=11)
    axes[0].set_ylabel("weighted BCE loss")
    axes[1].set_ylabel("macro-AP")
    for ax in axes:
        ax.set_xlabel("epoch")
    fig.suptitle("CNN (color) training, one line per outer fold: early stopping",
                 x=0.02, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig8_cnn_training")


def artwork(pid):
    arr = np.asarray(Image.open(IMAGES / f"{pid}.png").convert("RGBA"), dtype=float) / 255
    return arr[..., :3] * arr[..., 3:] + (1 - arr[..., 3:])


def pick_examples(p, correct, n=6):
    top_type = p["top3"].str.split(" ").str[0]
    top_score = p["top3"].str.split(",").str[0].str.split(" ").str[-1].astype(float)
    true_sets = p["true"].str.split("/")
    hit = [t in s for t, s in zip(top_type, true_sets)]
    d = p.assign(top_type=top_type, top_score=top_score, hit=hit)
    d = d[d["exact"]] if correct else d[~d["hit"]]
    d = d.sort_values("top_score", ascending=False)
    key = "true" if correct else "top_type"
    return d.drop_duplicates(key).head(n)


def fig_examples(preds):
    p = preds["cnn_color"]
    rows = [("Confident and correct", pick_examples(p, True)),
            ("Confident but wrong", pick_examples(p, False))]
    fig, axes = plt.subplots(2, 6, figsize=(13, 7.4))
    for r, (title, d) in enumerate(rows):
        for ax, (_, row) in zip(axes[r], d.iterrows()):
            ax.imshow(artwork(row["id"]))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.grid(False)
            name = row["name"].replace("-", " ").title()
            ax.set_title(name, fontsize=11, loc="center")
            ax.set_xlabel(f"true: {row['true']}\npred: {row['pred']}\n"
                          f"top score {row['top_type']} {row['top_score']:.2f}",
                          fontsize=8.8, color=INK)
        axes[r][0].set_ylabel(title, fontsize=11.5, fontweight="bold", color=INK, labelpad=10)
    fig.suptitle("CNN (color): example test predictions", x=0.02, ha="left",
                 fontsize=12.5, fontweight="bold")
    fig.subplots_adjust(left=0.04, right=0.99, top=0.9, bottom=0.1, wspace=0.08, hspace=0.55)
    save(fig, "fig9_examples")


def fig_confusion(preds):
    """For Pokémon having type T (rows), share whose top predicted type is each type (columns)."""
    p = preds["cnn_color"]
    top = p["top3"].str.split(" ").str[0]
    M = np.zeros((len(TYPES), len(TYPES)))
    for true, t in zip(p["true"], top):
        for tt in true.split("/"):
            M[TYPES.index(tt), TYPES.index(t)] += 1
    M = M / M.sum(axis=1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(8, 7.2))
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=0.6)
    for i in range(len(TYPES)):
        for j in range(len(TYPES)):
            if M[i, j] >= 0.1:
                ax.text(j, i, f"{M[i, j]:.0%}".replace("%", ""), ha="center", va="center",
                        fontsize=7.5, color="white" if M[i, j] > 0.36 else INK)
    labels = [t.capitalize() for t in TYPES]
    ax.set_xticks(range(len(TYPES)), labels, rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(len(TYPES)), labels, fontsize=9)
    ax.set_xlabel("CNN's top predicted type")
    ax.set_ylabel("true type (dual-type Pokémon counted in both rows)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("share of row")
    cb.outline.set_visible(False)
    ax.set_title("CNN (color): top prediction by true type (% of row, shown when ≥ 10)")
    save(fig, "fig10_confusion")


def fig_hog():
    from skimage import exposure, feature, transform
    from features import HOG_SIZE, composite_gray, crop_to_square, load_image
    examples = {6: "Charizard", 25: "Pikachu", 94: "Gengar"}
    fig, axes = plt.subplots(3, 3, figsize=(8.4, 8.8))
    for row, (pid, name) in zip(axes, examples.items()):
        rgb, alpha, mask = load_image(IMAGES / f"{pid}.png")
        gray_sq = crop_to_square(composite_gray(rgb, alpha), mask, fill=1.0)
        g64 = transform.resize(gray_sq, (HOG_SIZE, HOG_SIZE), anti_aliasing=True)
        _, vis = feature.hog(g64, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                             block_norm="L2-Hys", visualize=True)
        vis = exposure.rescale_intensity(vis, in_range=(0, vis.max() * 0.6))
        row[0].imshow(artwork(pid))
        row[1].imshow(g64, cmap="gray")
        for x in range(0, HOG_SIZE + 1, 8):
            row[1].axhline(x - 0.5, color="#4ea1d3", lw=0.5)
            row[1].axvline(x - 0.5, color="#4ea1d3", lw=0.5)
        row[2].imshow(vis, cmap="magma")
        row[0].set_ylabel(name, fontsize=12, color=INK)
    for ax, t in zip(axes[0], ["artwork", "64×64 grayscale,\n8×8-pixel cells", "HOG: edge directions\nper cell"]):
        ax.set_title(t, fontsize=11, loc="center")
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
    fig.tight_layout()
    save(fig, "fig11_hog_example")


def main():
    FIG_DIR.mkdir(exist_ok=True)
    TAB_DIR.mkdir(exist_ok=True)
    style()

    meta = load_metadata()
    metrics = load_metrics()
    baselines = json.loads((RESULTS / "baselines.json").read_text())
    per_type = load_per_type()
    preds = load_predictions()

    print("tables:")
    table_main(metrics, baselines)
    table_per_fold(metrics)
    pt = table_per_type(per_type)
    table_settings(metrics)
    imp = table_importance()
    table_dataset(meta)
    table_bootstrap(preds, meta)

    print("figures:")
    fig_types(meta)
    fig_model_comparison(metrics, baselines)
    fig_paired_folds(metrics)
    fig_per_type_heatmap(pt)
    fig_color_dependence(pt)
    fig_group_importance(imp)
    fig_threshold_curves(metrics)
    fig_cnn_training(metrics)
    fig_examples(preds)
    fig_confusion(preds)
    fig_hog()
    plt.rcdefaults()
    plot_cv_diagram.main()


if __name__ == "__main__":
    main()
