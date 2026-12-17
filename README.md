# Predicting Pokémon Types from Artwork

STA-370 final project. How well can engineered visual features (random forest) and a
pretrained CNN predict a Pokémon's type(s) from its official artwork, and how much
does color contribute?

- **Data:** official artwork, types and evolution chains for all 1,025 species
  (default forms) from [PokéAPI](https://pokeapi.co/).
- **Task:** multilabel classification over 18 types (each Pokémon has 1 or 2).
- **Evaluation:** nested cross-validation grouped by evolution chain. Each of 5
  outer folds takes a turn as the test set while hyperparameters are tuned with
  4 inner folds on the rest, so every Pokémon is predicted once by a model that
  never saw its evolution family. Metrics (micro-F1, macro-F1, per-type F1,
  macro average precision) are reported pooled over all Pokémon and as
  mean ± SD across outer folds.
- **Decision rule:** always predict the top-scoring type, and add the runner-up if
  its score clears a threshold tuned on out-of-fold predictions.

## Reproducing the results

```bash
pip install -r requirements.txt   # PyTorch: see pytorch.org for your platform

python src/download_data.py   # ~1 min; data/pokemon.csv + data/images/
python src/features.py        # ~15 s; data/features.csv
python src/splits.py          # data/splits.csv: nested folds (shared with the CNN)
python src/baselines.py       # results/baselines.json

python src/train_rf.py --variant full        # ~15 min each
python src/train_rf.py --variant grayscale
python src/train_rf.py --variant color_only

python src/train_cnn.py --variant color      # ~5-10 min each on an Apple-silicon GPU
python src/train_cnn.py --variant grayscale

python src/make_figures.py    # ~1 min; figures/ and figures/tables/ from results/
```

The training scripts must have been run (or `results/` used as committed) before
`make_figures.py`. Optional walkthrough: `notebooks/rf_walkthrough.ipynb` runs the
random forest grid search, threshold choice and test evaluation for one outer fold,
step by step with plots (~3 min).

## Files

| File | Purpose |
|---|---|
| `src/common.py` | Paths, type list, feature groups, decision rule, metrics |
| `src/download_data.py` | Downloads and caches metadata and artwork from PokéAPI |
| `src/features.py` | Engineered features in five groups: `color`, `intensity`, `shape`, `texture`, `hog` |
| `src/splits.py` | Nested CV folds (5 outer, 4 inner), grouped by evolution chain and stratified by primary type |
| `src/baselines.py` | Prevalence and random baselines (no image information) |
| `src/train_rf.py` | Nested CV: inner grid search and threshold tuning, outer-fold evaluation, grouped permutation importance |
| `src/train_cnn.py` | Fine-tunes a pretrained ResNet-18 on the same outer folds; inner fold 0 is the validation set for early stopping and threshold choice |
| `src/make_figures.py` | All report and presentation figures (`figures/fig*.png/.pdf`) and summary tables (`figures/tables/*.csv/.md`), including the paired cluster bootstrap |
| `src/plot_cv_diagram.py` | Diagram of the nested cross-validation design (`figures/nested_cv.png`) |
| `notebooks/rf_walkthrough.ipynb` | Step-by-step random forest grid search and evaluation for one outer fold |
| `report/` | Final report |

## Random forest variants

| Variant | Feature groups | Purpose |
|---|---|---|
| `full` | all | main traditional model |
| `grayscale` | intensity, shape, texture, hog | what is left without color; matches the grayscale CNN |
| `color_only` | color | how far color alone gets |

Each run writes to `results/rf_<variant>/`: `metrics.json`, `per_type.csv`,
`predictions.csv` (every Pokémon's outer-fold prediction), `cv_results.csv`,
`threshold_curve.csv`, and (for multi-group variants) `group_importance.csv`.

## CNN variants

| Variant | Input | Purpose |
|---|---|---|
| `color` | RGB artwork | main deep learning model; also scored on grayscale test images to measure reliance on color |
| `grayscale` | grayscale artwork (3 identical channels) | what a CNN can learn without color |

Each run writes to `results/cnn_<variant>/` (`metrics.json`, `per_type.csv`,
`predictions.csv`, `training_log.csv`, `threshold_curve.csv`; the color run adds
`per_type_on_gray.csv`) and saves each fold's weights to `models/`.
