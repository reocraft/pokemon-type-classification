"""Naive baselines that use no image information, scored with the same outer folds.

    prevalence  every Pokémon gets the same scores (its outer training fold's
                type frequencies), so the decision rule always predicts the most
                common type
    random      types drawn at random to match training frequencies: the
                primary type in proportion to type frequency, and a second
                type with the training dual-type rate (averaged over 200 draws)

Output
    results/baselines.json

Usage
    python src/baselines.py
"""

import json

import numpy as np
import pandas as pd

from common import (DATA, RESULTS, SEED, TYPES, evaluate, label_matrix,
                    load_metadata, predict_types)

N_DRAWS = 200


def random_predictions(n, p_type, p_dual, rng):
    pred = np.zeros((n, len(TYPES)), dtype=int)
    first = rng.choice(len(TYPES), size=n, p=p_type)
    pred[np.arange(n), first] = 1
    for i in np.flatnonzero(rng.random(n) < p_dual):
        p2 = p_type.copy()
        p2[first[i]] = 0
        pred[i, rng.choice(len(TYPES), p=p2 / p2.sum())] = 1
    return pred


def main():
    meta = load_metadata().set_index("id")
    outer = pd.read_csv(DATA / "splits.csv", index_col="id").loc[meta.index, "outer_fold"].to_numpy()
    Y = label_matrix(meta)
    rng = np.random.default_rng(SEED)

    prevalence = np.zeros_like(Y)
    random_draws = np.zeros((N_DRAWS,) + Y.shape, dtype=int)
    for k in np.unique(outer):
        tr, te = outer != k, outer == k
        freq = Y[tr].mean(axis=0)
        prevalence[te] = predict_types(np.tile(freq, (te.sum(), 1)))
        p_dual = (Y[tr].sum(axis=1) == 2).mean()
        for d in range(N_DRAWS):
            random_draws[d][te] = random_predictions(te.sum(), freq / freq.sum(), p_dual, rng)

    results = {"prevalence": evaluate(Y, prevalence)}
    draws = pd.DataFrame([evaluate(Y, p) for p in random_draws])
    results["random"] = {k: float(draws[k].mean()) for k in draws.columns}
    results["random"]["sd_over_draws"] = {k: float(draws[k].std()) for k in draws.columns if k != "n"}

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "baselines.json").write_text(json.dumps(results, indent=2))
    for name, m in results.items():
        print(f"{name:10s} micro-F1 {m['micro_f1']:.3f}  macro-F1 {m['macro_f1']:.3f}  "
              f"exact {m['exact_match']:.3f}")


if __name__ == "__main__":
    main()
