# Project context: Pokémon type classification (STA-370 final project)

STA-370 (Intro to Machine Learning, Fall 2026) final project, done individually.
This is pathway 1 of the assignment: comparing deep learning with feature engineering on images.

**Research question:** How well can engineered visual features (random forest) and a
pretrained CNN predict Pokémon types from official artwork, and how much does color
contribute to their performance?

## Assignment requirements and deadlines
- **Code repository:** organized, documented Python files (not just notebooks) that recreate the main results.
- **Presentation:** about 10 minutes, conference style, given Tue 12/8 or Thu 12/10. Methods that weren't
  covered in class (ResNet / transfer learning, Grad-CAM) need to be explained.
- **Report:** 3–5 pages, not counting figures, tables or references. Formal scientific tone,
  structured as Intro / Methods / Results / Discussion / References. Due **Fri 12/18, 5 PM**, via P-web.
  Graded on structure, technical correctness, level of detail, coherence and professionalism.
- This repository is **private**. Before submitting, add the instructor as a collaborator or make it public.

## Key design decisions (and why)
- **Data:** 1,025 species from PokéAPI, default forms only, official artwork (RGBA with transparent
  background), current types (e.g. Clefairy is Fairy), 540 evolution chains.
- **Multilabel task:** 18 types; each Pokémon has 1 or 2 types (about half have 2).
- **Decision rule** (`common.predict_types`): always predict the top-scoring type, and add the runner-up
  if its score is at least a threshold. The threshold is tuned on held-out predictions, never on the test fold.
- **Nested CV grouped by evolution chain** (`splits.py`): 5 outer folds (each one is the test set once)
  and 4 inner folds inside each outer training set, stratified by primary type. Every Pokémon is
  predicted once by a model that never saw its evolution family. Families must stay together, or
  relatives (Charmander and Charizard) leak information between training and test.
- **Random forest:** hyperparameters are chosen by inner-CV **macro average precision**, not F1.
  The forest's probabilities are small with 18 types, so a fixed F1 threshold misjudged the models.
  The threshold is then chosen from inner out-of-fold predictions. PCA on HOG sits *inside* the
  pipeline to avoid leakage. Don't use the out-of-bag score: it isn't grouped by chain.
  `class_weight="balanced_subsample"`.
- **Feature groups** (`features.py`, computed only on the Pokémon's pixels via the alpha mask):
  color 29, intensity 12, shape 16, texture 11, HOG 1,764.
  RF variants: `full` (all groups), `grayscale` (all except color), `color_only`.
- **CNN** (`train_cnn.py`): ResNet-18 pretrained on ImageNet with an 18-output sigmoid head and
  binary cross-entropy weighted by negative/positive ratio. AdamW with learning rates 1e-4 (pretrained
  layers) and 1e-3 (head), cosine schedule, batch size 32, at most 30 epochs, early stopping with
  patience 6 on validation macro-AP. Inner fold 0 of each outer split is the validation set (early
  stopping and threshold). The final model is not refit on training plus validation. Augmentation is
  flips and small affine transforms; **no color jitter**, so the color experiment stays clean.
  Variants: `color` (also scored on grayscale test images) and `grayscale`.
  Runs on Apple-silicon GPU (MPS), about 1–1.5 minutes per fold; results vary slightly between runs.
- **Baselines:** prevalence (always the most common type) and random (matching type frequencies).

## Results (nested CV, pooled over all 1,025 Pokémon)
| Model | Micro-F1 | Macro-F1 | Macro-AP (fold mean) | Exact match | At least 1 correct |
|---|---|---|---|---|---|
| Prevalence baseline | 0.120 | 0.015 | – | 7.2% | – |
| Random baseline | 0.092 | 0.084 | – | 1.8% | – |
| RF grayscale | 0.202 | 0.151 | 0.177 | 1.7% | 33.6% |
| RF color only | 0.288 | 0.240 | 0.260 | 3.3% | 47.6% |
| RF full | 0.298 | 0.241 | 0.269 | 3.8% | 48.8% |
| CNN grayscale | 0.239 | 0.230 | 0.233 | 4.6% | 36.4% |
| **CNN color** | **0.354** | **0.323** | **0.333** | **10.3%** | **52.5%** |
| CNN color, tested on grayscale images | 0.203 | 0.175 | – | – | – |

Fold-level SD of macro-F1 is about 0.03 for every model. Report macro-AP as the fold mean: the
pooled value mixes scores from 5 different models.

**Main findings**
1. The CNN beats the RF in **all 5 outer folds** (macro-F1 per fold: CNN 0.343 / 0.295 / 0.331 / 0.331 / 0.275,
   RF 0.244 / 0.188 / 0.257 / 0.245 / 0.266). The comparison is paired because the folds are identical.
2. Removing color costs both models about 0.09 macro-F1.
3. The RF is essentially a color classifier: 29 color features match all 1,832 features. Grouped
   permutation importance (macro-F1 drop): color 0.118, intensity 0.026, shape 0.019, HOG 0.007, texture 0.006.
4. The grayscale CNN (0.230) nearly matches the full RF (0.241). Shape does carry type information;
   the CNN learns to use it, and the hand-made shape features capture little of it.
5. The color-trained CNN tested on grayscale images (0.175) does worse than a grayscale-trained CNN (0.230),
   which points to color shortcut learning.
6. Per-type: color-defined types collapse without color (Fire 0.49 → 0.00, Grass 0.64 → 0.03 for the
   color CNN tested on grayscale images). Flying (CNN 0.52, grayscale 0.47) and Ghost (0.31 / 0.32) are
   learned from shape. Ghost and Fighting are only learned by the CNN (the RF scores 0.00). Story-defined
   types (Psychic, Ground) are hard for both models.

**Limitations to state in the report:** non-relatives that look alike can't be separated by chain
(Paradox Pokémon, e.g. Iron Moth vs. Volcarona); art style changes across generations; a single
CNN architecture with little tuning; the CNN isn't refit after early stopping and GPU training isn't
perfectly repeatable; permutation importance is computed on the outer test folds; the RF threshold
hit the bottom of its grid (0.02, i.e. nearly always two types) in a few folds.

## Files and how to run
```bash
pip install -r requirements.txt
python3 src/download_data.py   # data/pokemon.csv, data/images/ (git-ignored), data/raw/ cache
python3 src/features.py        # data/features.csv (git-ignored)
python3 src/splits.py          # data/splits.csv: committed, so splits are reproducible
python3 src/baselines.py
python3 src/train_rf.py --variant full|grayscale|color_only   # ~15 min each (CPU)
python3 src/train_cnn.py --variant color|grayscale             # ~6 min each (GPU)
# quick tests (overwrite that variant's results!):
python3 src/train_rf.py --variant full --quick
python3 src/train_cnn.py --variant color --folds 0 --max-epochs 2
```
- `src/common.py`: paths, `TYPES`, feature groups and variants, decision rule, metrics,
  `choose_threshold`, `prediction_table`, shared by both models.
- `results/<model>_<variant>/`: `metrics.json` (pooled, per-fold, fold mean/SD, chosen settings),
  `per_type.csv`, `predictions.csv` (every Pokémon, with top-3 scores), plus logs.
- `models/` (git-ignored): CNN weights per fold, `cnn_<variant>_fold<k>.pt`, needed for Grad-CAM.

## Next steps
1. `make_figures.py`: macro-F1 bar chart with fold SD; per-type F1 for the 4 models; per-type drop
   from color to grayscale; group permutation importance.
2. Grad-CAM heatmaps from the saved fold models (cite Selvaraju et al. 2017), plus example confident
   correct and incorrect predictions. The proposal promised this visual analysis.
3. Optional `predict.py` demo (predict types for any image) for the presentation.
4. Write the report (outline: Intro → Methods 2.1 data, 2.2 evaluation design, 2.3 RF, 2.4 CNN,
   2.5 software → Results → Discussion with limitations → References).
   References: Breiman 2001; He et al. 2016; Deng et al. 2009; Dalal & Triggs 2005; Ojala et al. 2002;
   Hu 1962; Varma & Simon 2006; Geirhos et al. 2020; Pedregosa et al. 2011; Paszke et al. 2019; PokéAPI.

## Working preferences
- The user is a student and wants explanations of the choices made, not just code.
- Propose changes before applying them; the permission prompt serves as the approval step.
