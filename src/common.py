"""Shared constants and helpers for the Pokémon type classification project.

Every script imports paths, the type list, the multilabel decision rule, and the
evaluation metrics from here, so the random forest and the CNN are scored in
exactly the same way.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
IMAGES = DATA / "images"
RESULTS = ROOT / "results"

SEED = 370

TYPES = [
    "normal", "fire", "water", "grass", "electric", "ice", "fighting", "poison",
    "ground", "flying", "psychic", "bug", "rock", "ghost", "dragon", "dark",
    "steel", "fairy",
]

# Feature columns are named "<group>__<name>". Each variant is the list of
# groups it is allowed to use.
#   color     - anything that needs hue/saturation (lost in grayscale)
#   intensity - brightness statistics (survive grayscale)
#   shape     - silhouette descriptors from the alpha mask
#   texture   - LBP histogram and interior edge density
#   hog       - histogram of oriented gradients
FEATURE_GROUPS = ["color", "intensity", "shape", "texture", "hog"]
VARIANTS = {
    "full": FEATURE_GROUPS,
    "grayscale": ["intensity", "shape", "texture", "hog"],
    "color_only": ["color"],
}

DEFAULT_SECOND_THRESH = 0.35


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_metadata() -> pd.DataFrame:
    """One row per species: id, name, generation, chain_id, type1, type2, ..."""
    df = pd.read_csv(DATA / "pokemon.csv")
    df["type2"] = df["type2"].fillna("")
    return df


def label_matrix(df: pd.DataFrame) -> np.ndarray:
    """Binary (n, 18) matrix with a 1 for each of a Pokémon's types."""
    Y = np.zeros((len(df), len(TYPES)), dtype=int)
    for i, (t1, t2) in enumerate(zip(df["type1"], df["type2"])):
        Y[i, TYPES.index(t1)] = 1
        if t2:
            Y[i, TYPES.index(t2)] = 1
    return Y


def select_columns(columns, groups):
    """Feature column names belonging to the given groups, in original order."""
    prefixes = tuple(f"{g}__" for g in groups)
    return [c for c in columns if c.startswith(prefixes)]


# ---------------------------------------------------------------------------
# Multilabel decision rule
# ---------------------------------------------------------------------------

def predict_types(proba: np.ndarray, second_thresh: float = DEFAULT_SECOND_THRESH) -> np.ndarray:
    """Always predict the top-scoring type; add the runner-up if it clears the threshold.

    Every Pokémon has one or two types, so this guarantees one or two predictions.
    """
    pred = np.zeros(proba.shape, dtype=int)
    order = np.argsort(-proba, axis=1)
    rows = np.arange(len(proba))
    pred[rows, order[:, 0]] = 1
    second = proba[rows, order[:, 1]] >= second_thresh
    pred[rows[second], order[second, 1]] = 1
    return pred


def stacked_proba(model, X) -> np.ndarray:
    """(n, 18) matrix of P(type present) from a multi-output sklearn classifier.

    A multi-output RandomForest returns one (n, n_classes) array per type. If a
    type never appears in a training fold its array has a single column, which
    is handled by returning zeros for that type.
    """
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    probs = model.predict_proba(X)
    cols = []
    for p, classes in zip(probs, est.classes_):
        classes = list(classes)
        cols.append(p[:, classes.index(1)] if 1 in classes else np.zeros(len(p)))
    return np.column_stack(cols)


def make_macro_f1_scorer(second_thresh: float = DEFAULT_SECOND_THRESH):
    """Scorer for GridSearchCV that applies the same decision rule used at test time."""
    def scorer(model, X, y):
        pred = predict_types(stacked_proba(model, X), second_thresh)
        return f1_score(y, pred, average="macro", zero_division=0)
    return scorer


def macro_ap_scorer(model, X, y):
    """Macro-averaged average precision: how well each type is ranked, per type.

    Threshold-free, so it is used for hyperparameter selection; the second-type
    threshold is tuned afterwards on out-of-fold predictions.
    """
    return average_precision_score(y, stacked_proba(model, X), average="macro")


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(Y_true: np.ndarray, Y_pred: np.ndarray) -> dict:
    """Summary metrics for multilabel predictions."""
    exact = (Y_true == Y_pred).all(axis=1)
    # Was the predicted top type one of the true types?
    any_hit = ((Y_true == 1) & (Y_pred == 1)).any(axis=1)
    return {
        "micro_f1": f1_score(Y_true, Y_pred, average="micro", zero_division=0),
        "macro_f1": f1_score(Y_true, Y_pred, average="macro", zero_division=0),
        "samples_f1": f1_score(Y_true, Y_pred, average="samples", zero_division=0),
        "exact_match": exact.mean(),
        "at_least_one_correct": any_hit.mean(),
        "n": int(len(Y_true)),
    }


def per_type_table(Y_true: np.ndarray, Y_pred: np.ndarray) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(Y_true, Y_pred, zero_division=0)
    return pd.DataFrame(
        {"type": TYPES, "precision": p, "recall": r, "f1": f, "support": s}
    ).sort_values("f1", ascending=False)


def full_metrics(Y_true: np.ndarray, Y_pred: np.ndarray, proba: np.ndarray) -> dict:
    """evaluate() plus macro average precision, which needs the scores."""
    m = evaluate(Y_true, Y_pred)
    m["macro_ap"] = average_precision_score(Y_true, proba, average="macro")
    return m


def choose_threshold(proba: np.ndarray, Y: np.ndarray, grid) -> tuple:
    """Second-type threshold maximizing macro-F1 on held-out predictions."""
    grid = np.round(np.asarray(grid), 2)
    scores = [f1_score(Y, predict_types(proba, t), average="macro", zero_division=0) for t in grid]
    curve = pd.DataFrame({"second_thresh": grid, "macro_f1": scores})
    return float(grid[int(np.argmax(scores))]), curve


def types_to_str(row: np.ndarray) -> str:
    return "/".join(TYPES[i] for i in np.flatnonzero(row))


def prediction_table(meta: pd.DataFrame, Y, pred, proba, outer_fold) -> pd.DataFrame:
    """Every Pokémon's true types, predicted types and top-3 scores."""
    top3 = np.argsort(-proba, axis=1)[:, :3]
    return pd.DataFrame({
        "id": meta.index,
        "name": meta["name"].to_numpy(),
        "generation": meta["generation"].to_numpy(),
        "outer_fold": outer_fold,
        "true": [types_to_str(r) for r in Y],
        "pred": [types_to_str(r) for r in pred],
        "exact": (Y == pred).all(axis=1),
        "top3": [", ".join(f"{TYPES[j]} {proba[i, j]:.2f}" for j in row) for i, row in enumerate(top3)],
    })
