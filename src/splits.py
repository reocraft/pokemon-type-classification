"""Create nested cross-validation folds, grouped by evolution chain.

Output
    data/splits.csv  columns:
        id, chain_id
        outer_fold      0-4: the outer fold in which this Pokémon is a test case
        inner_fold_<k>  for outer split k: this Pokémon's inner fold (0-3) used
                        for tuning, or -1 if it is in outer test fold k

Nested CV: each outer fold takes a turn as the test set while models are tuned
with an inner CV on the remaining four folds. Every Pokémon is therefore
predicted exactly once by a model that never saw its evolution family, either
for training or for tuning.

All folds keep evolution families together and are stratified on primary type
so rare types appear in every fold. The random forest and the CNN both read
this file, so they use identical splits.

Usage
    python src/splits.py
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import DATA, SEED, load_metadata

N_OUTER = 5
N_INNER = 4


def grouped_folds(df, n_splits, seed):
    """Fold number (0..n_splits-1) for each row of df."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for k, (_, idx) in enumerate(cv.split(df, df["type1"], groups=df["chain_id"])):
        fold[idx] = k
    return fold


def main():
    meta = load_metadata()
    out = pd.DataFrame({"id": meta["id"], "chain_id": meta["chain_id"]})
    out["outer_fold"] = grouped_folds(meta, N_OUTER, SEED)

    for k in range(N_OUTER):
        train_idx = np.flatnonzero(out["outer_fold"] != k)
        col = np.full(len(meta), -1)
        col[train_idx] = grouped_folds(meta.iloc[train_idx], N_INNER, SEED + 1 + k)
        out[f"inner_fold_{k}"] = col

    # Sanity checks: no evolution chain is ever split across folds.
    fold_cols = ["outer_fold"] + [f"inner_fold_{k}" for k in range(N_OUTER)]
    for c in fold_cols:
        assert out.groupby("chain_id")[c].nunique().max() == 1, c

    out.to_csv(DATA / "splits.csv", index=False)
    print(f"wrote {DATA / 'splits.csv'}")
    print(out.groupby("outer_fold").agg(pokemon=("id", "size"), chains=("chain_id", "nunique")))

    # Type counts (either slot) per outer fold, to confirm every type appears in each.
    long = meta.assign(fold=out["outer_fold"]).melt(id_vars="fold", value_vars=["type1", "type2"])
    long = long[long["value"] != ""]
    counts = long.groupby(["value", "fold"]).size().unstack(fill_value=0)
    print(counts.assign(total=counts.sum(axis=1)).sort_values("total"))


if __name__ == "__main__":
    main()
