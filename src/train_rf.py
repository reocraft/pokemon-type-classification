"""Train and evaluate a random forest on the engineered features with nested CV.

For each of the 5 outer folds (see splits.py):
    1. Grid search over PCA size (for HOG) and forest hyperparameters using the
       4 inner folds. Settings are compared by macro average precision, which
       does not depend on a decision threshold.
    2. Choose the second-type threshold from inner out-of-fold predictions of
       the best model.
    3. Refit on the whole outer training set (done by GridSearchCV) and predict
       the outer test fold.
    4. Grouped permutation importance on the outer test fold: shuffle a whole
       feature group at once and measure the drop in F1.

Every Pokémon is predicted once, by a model that never saw its evolution family.
Results are reported pooled over all Pokémon and as mean +/- SD across folds.

Outputs (results/rf_<variant>/)
    metrics.json           pooled metrics, per-fold metrics, chosen settings
    per_type.csv           pooled per-type precision / recall / F1
    predictions.csv        every Pokémon's true and predicted types, top-3 scores
    cv_results.csv         inner grid-search results for every outer fold
    threshold_curve.csv    inner out-of-fold macro-F1 vs. threshold, per fold
    group_importance.csv   permutation importance per group, averaged over folds

Usage
    python src/train_rf.py --variant full        # all feature groups
    python src/train_rf.py --variant grayscale   # no color features
    python src/train_rf.py --variant color_only
    add --quick for a tiny grid while testing
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.pipeline import Pipeline

from common import (DATA, RESULTS, SEED, VARIANTS, choose_threshold, full_metrics,
                    label_matrix, load_metadata, macro_ap_scorer, per_type_table,
                    predict_types, prediction_table, select_columns, stacked_proba)


def load_data(variant):
    meta = load_metadata().set_index("id")
    feats = pd.read_csv(DATA / "features.csv", index_col="id")
    splits = pd.read_csv(DATA / "splits.csv", index_col="id")
    ids = splits.index.intersection(feats.index)
    meta, feats, splits = meta.loc[ids], feats.loc[ids], splits.loc[ids]

    cols = select_columns(feats.columns, VARIANTS[variant])
    X = feats[cols].to_numpy()
    Y = label_matrix(meta)
    return meta, splits, cols, X, Y


def build_pipeline(cols):
    hog_idx = [i for i, c in enumerate(cols) if c.startswith("hog__")]
    other_idx = [i for i, c in enumerate(cols) if not c.startswith("hog__")]
    rf = RandomForestClassifier(class_weight="balanced_subsample", random_state=SEED, n_jobs=1)

    if hog_idx:
        # PCA is fitted inside the pipeline, so it only ever sees training folds.
        pre = ColumnTransformer([
            ("hog_pca", PCA(random_state=SEED), hog_idx),
            ("rest", "passthrough", other_idx),
        ])
    else:
        pre = "passthrough"
    return Pipeline([("pre", pre), ("rf", rf)]), bool(hog_idx)


def param_grid(has_hog, quick):
    if quick:
        grid = {"rf__n_estimators": [200], "rf__max_features": ["sqrt"],
                "rf__min_samples_leaf": [1, 3]}
        if has_hog:
            grid["pre__hog_pca__n_components"] = [50]
        return grid
    grid = {
        "rf__n_estimators": [500],
        "rf__max_features": ["sqrt", 0.1, 0.3],
        "rf__min_samples_leaf": [1, 3, 5],
        "rf__max_depth": [None, 15],
    }
    if has_hog:
        grid["pre__hog_pca__n_components"] = [25, 50, 100]
    return grid


def out_of_fold_proba(model, X, Y, folds):
    """Probabilities for each Pokémon from a model that never saw its fold."""
    proba = np.zeros(Y.shape)
    for k in np.unique(folds):
        val = folds == k
        m = clone(model).set_params(rf__n_jobs=-1).fit(X[~val], Y[~val])
        proba[val] = stacked_proba(m, X[val])
    return proba


RF_THRESH_GRID = np.arange(0.02, 0.61, 0.02)


def group_permutation_importance(model, X, Y, cols, thresh, rng, n_repeats=10):
    """Drop in F1 when all columns of one feature group are shuffled together."""
    base_pred = predict_types(stacked_proba(model, X), thresh)
    base = {"macro_f1": f1_score(Y, base_pred, average="macro", zero_division=0),
            "micro_f1": f1_score(Y, base_pred, average="micro", zero_division=0)}
    rows = []
    for g in sorted({c.split("__")[0] for c in cols}):
        idx = [i for i, c in enumerate(cols) if c.startswith(f"{g}__")]
        for r in range(n_repeats):
            Xp = X.copy()
            Xp[:, idx] = X[rng.permutation(len(X))][:, idx]
            pred = predict_types(stacked_proba(model, Xp), thresh)
            rows.append({
                "group": g, "n_features": len(idx), "repeat": r,
                "macro_f1_drop": base["macro_f1"] - f1_score(Y, pred, average="macro", zero_division=0),
                "micro_f1_drop": base["micro_f1"] - f1_score(Y, pred, average="micro", zero_division=0),
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Random forest on engineered features (nested CV)")
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument("--quick", action="store_true", help="tiny grid for testing")
    args = parser.parse_args()

    out_dir = RESULTS / f"rf_{args.variant}"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta, splits, cols, X, Y = load_data(args.variant)
    outer = splits["outer_fold"].to_numpy()
    pipe, has_hog = build_pipeline(cols)
    grid = param_grid(has_hog, args.quick)
    print(f"variant={args.variant}: {len(cols)} features, {len(X)} Pokémon, "
          f"{len(np.unique(outer))} outer folds")

    proba_all = np.zeros(Y.shape)
    pred_all = np.zeros(Y.shape, dtype=int)
    fold_rows, cv_tables, curves, importances = [], [], [], []
    rng = np.random.default_rng(SEED)
    multi_group = len({c.split("__")[0] for c in cols}) > 1

    for k in np.unique(outer):
        t0 = time.time()
        tr, te = outer != k, outer == k
        inner = splits[f"inner_fold_{k}"].to_numpy()[tr]

        # 1. Hyperparameter search on the inner folds
        search = GridSearchCV(pipe, grid, scoring=macro_ap_scorer,
                              cv=PredefinedSplit(inner), n_jobs=-1, refit=True)
        search.fit(X[tr], Y[tr])
        cv_tables.append(pd.DataFrame(search.cv_results_).assign(outer_fold=k))

        # 2. Second-type threshold from inner out-of-fold predictions
        oof = out_of_fold_proba(search.best_estimator_, X[tr], Y[tr], inner)
        thresh, curve = choose_threshold(oof, Y[tr], RF_THRESH_GRID)
        curves.append(curve.assign(outer_fold=k))

        # 3. Predict the outer test fold with the model refit on the outer training set
        model = search.best_estimator_.set_params(rf__n_jobs=-1)
        proba_all[te] = stacked_proba(model, X[te])
        pred_all[te] = predict_types(proba_all[te], thresh)
        fm = full_metrics(Y[te], pred_all[te], proba_all[te])
        fold_rows.append({"outer_fold": int(k), "best_params": search.best_params_,
                          "inner_cv_macro_ap": search.best_score_, "second_thresh": thresh, **fm})

        # 4. Feature-group importance on this outer test fold
        if multi_group:
            importances.append(group_permutation_importance(
                model, X[te], Y[te], cols, thresh, rng).assign(outer_fold=k))

        print(f"fold {k}: test macro-F1 {fm['macro_f1']:.3f}, micro-F1 {fm['micro_f1']:.3f}, "
              f"threshold {thresh}, {time.time() - t0:.0f}s, best {search.best_params_}")

    # Pooled results over every Pokémon
    pooled = full_metrics(Y, pred_all, proba_all)
    folds = pd.DataFrame(fold_rows)
    metric_names = [c for c in folds.columns if c not in ("outer_fold", "best_params", "n")]

    per_type_table(Y, pred_all).to_csv(out_dir / "per_type.csv", index=False)
    prediction_table(meta, Y, pred_all, proba_all, outer).to_csv(out_dir / "predictions.csv", index=False)
    pd.concat(cv_tables).sort_values(["outer_fold", "rank_test_score"]).to_csv(
        out_dir / "cv_results.csv", index=False)
    pd.concat(curves).to_csv(out_dir / "threshold_curve.csv", index=False)

    if importances:
        imp = (pd.concat(importances)
               .groupby(["group", "n_features"])[["macro_f1_drop", "micro_f1_drop"]]
               .agg(["mean", "std"]))
        imp.columns = ["_".join(c) for c in imp.columns]
        imp = imp.reset_index().sort_values("macro_f1_drop_mean", ascending=False)
        imp.to_csv(out_dir / "group_importance.csv", index=False)
        print("\ngroup permutation importance (averaged over outer test folds):")
        print(imp.round(3).to_string(index=False))

    summary = {
        "variant": args.variant,
        "n_features": len(cols),
        "pooled": pooled,
        "fold_mean": folds[metric_names].mean().to_dict(),
        "fold_sd": folds[metric_names].std().to_dict(),
        "per_fold": fold_rows,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2, default=str))

    print("\npooled over all Pokémon            (mean ± SD across outer folds)")
    for name in ["micro_f1", "macro_f1", "macro_ap", "exact_match", "at_least_one_correct"]:
        print(f"  {name:22s} {pooled[name]:.3f}      "
              f"({summary['fold_mean'][name]:.3f} ± {summary['fold_sd'][name]:.3f})")
    print(f"\nresults saved to {out_dir}")


if __name__ == "__main__":
    main()
