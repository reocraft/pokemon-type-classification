# Predicting Pokémon Types from Official Artwork: Engineered Features versus a Pretrained CNN

Reo Saito · STA-370 · Professor Miller · December 2026

---

## 1. Introduction

**Motivation.** Each Pokémon's design often hints at its type. Fire types are frequently red or orange, Water types blue, and Flying types often have wings. This project asks whether a Pokémon's types can be predicted from its official artwork alone using machine learning. There are currently 1,025 Pokémon, and each has one or two types out of 18 (for example Fire, Grass, Water and Dragon). We also measure how much color contributes to these predictions, by comparing models trained on color images with models trained on grayscale versions of the same images. This shows how much shape and texture contribute on their own, and how much color adds on top of that.

**Challenges.** The task has three main difficulties:

1. *Small dataset.* Only one official artwork is available per Pokémon, giving 1,025 images in total. This is small for training image models and shaped several design decisions (Section 2).
2. *Class imbalance.* The types are not evenly represented: 154 Pokémon are Water type, while only 48 are Ice type. This affects both the choice of evaluation metric and how errors are weighted during training.
3. *Multilabel output.* 51.3% of Pokémon have two types. A model must therefore decide whether a Pokémon has one or two types, and if two, which second type. Predicting both types correctly is considerably harder than predicting one.

**Background.** Traditional approaches to image classification rely on handcrafted features such as histograms of oriented gradients (HOG; Dalal & Triggs, 2005), color statistics and texture descriptors (Ojala et al., 2002). These are then passed to a classifier such as a random forest (Breiman, 2001). Such features are interpretable and data-efficient, but they capture only properties that a human explicitly designs and chooses. Convolutional neural networks (CNNs), by contrast, learn their features directly from the images, but typically require very large datasets. Transfer learning addresses this by starting from a network pretrained on a large dataset such as ImageNet (Deng et al., 2009) and adapting it to the new task. Networks also tend to rely on whichever cue most easily predicts the label, a behavior termed shortcut learning (Geirhos et al., 2020). Pokémon types are an interesting test case for this: types such as Fire and Water have strong color associations, whereas types such as Psychic and Fighting have much weaker ties to any color.

**Research question and hypotheses.** How well can engineered visual features with a random forest, and a pretrained CNN, predict Pokémon types from official artwork, and how much does color contribute? We hypothesized that (1) the CNN would outperform the random forest, and (2) removing color would substantially reduce the performance of both models.

---

## 2. Methods

### 2.1 Data

All data were obtained from PokéAPI. The dataset consists of the official artwork of all 1,025 Pokémon species. Only default forms were used, with each Pokémon's current types. For example, Togekiss was Normal/Flying until Generation 5 and has been Fairy/Flying since Generation 6; the latter was used. The species span 9 generations and 540 evolution chains. Each image is a 475 × 475 RGBA PNG with a transparent background, so the background contributes no information or noise. Each Pokémon carries one or two of 18 type labels (Figure 1; Table 1). The random forest's features were computed from the full-resolution images, using only the Pokémon's own pixels (Section 2.3). For the CNN, the images were cropped and resized to the input format of the pretrained network (Section 2.4).

*Table 1: dataset summary (`figures/tables/dataset_summary.md`). Figure 1: `fig1_types`.*

### 2.2 Evaluation design

**Nested cross-validation.** Model performance was estimated with nested cross-validation (Varma & Simon, 2006), so that no data used to select hyperparameters or decision thresholds was also used to report performance. With only 1,025 Pokémon, a single held-out test set would be small and its score noisy. Cross-validation instead lets every Pokémon serve as test data exactly once. The 1,025 Pokémon were divided into five outer folds. Each outer fold served once as the test set, and the remaining four folds (approximately 820 Pokémon) formed the outer training set. Within each outer training set, Pokémon were further divided into four inner folds, which were used for all model selection. The outer test fold was used only once, to score the final model of that split. Every Pokémon therefore received exactly one prediction, from a model that had no access to it during training or tuning (Figure 2).

**Grouping by evolution chain.** Pokémon in the same evolutionary line (e.g., Charmander, Charmeleon and Charizard) typically share colors, body shapes and types. If a family were split between training and test sets, a model could succeed by recognizing the family rather than by learning visual cues associated with types. This is effectively data leakage and would inflate performance estimates. All outer and inner folds were therefore grouped by evolution chain (540 chains), so that each family appeared in only one fold. Folds were also stratified by primary type, so that every fold contains roughly the same proportion of each type and rare types such as Ice are represented in all of them (StratifiedGroupKFold; Pedregosa et al., 2011). Both models used identical folds, which makes the comparison between them paired.

**Use of the inner folds.** The two models used the inner folds differently, because of their computational cost. For the random forest, hyperparameters were selected by a grid search with full four-fold inner cross-validation: each candidate setting was trained on three inner folds and evaluated on the fourth, rotating through all four (Section 2.3). For the CNN, training four networks per outer fold was impractical. Inner fold 0 therefore served as a single validation set, and the network was trained on the remaining three inner folds (Section 2.4). In both cases, the outer test fold was never used for any choice.

**Decision rule.** Each model outputs a score between 0 and 1 for each of the 18 types. Since every Pokémon has one or two types, predictions were formed by always assigning the highest-scoring type, and assigning the second-highest-scoring type only if its score exceeded a threshold. The threshold was selected to maximize macro-F1 on held-out predictions from within the outer training set: out-of-fold inner predictions for the random forest, and the validation fold for the CNN.

**Metrics.** Because the types are imbalanced (from 154 Water-type to 48 Ice-type Pokémon), the primary metric was macro-averaged F1. It computes F1 separately for each type and averages them, so rare types such as Ice count as much as common types such as Water. We also report:

- micro-averaged F1, which weights each prediction equally;
- exact-match accuracy, the proportion of Pokémon whose full set of types was predicted correctly;
- the proportion of Pokémon with at least one correct type.

Macro-averaged average precision (macro-AP) measures how well the scores rank Pokémon of each type and requires no threshold. It was used for model selection and is reported as a secondary metric. F1-based metrics were pooled over all 1,025 out-of-fold predictions, and their variability is summarized by the mean and standard deviation across the five outer folds. Macro-AP is reported as the fold mean only, since pooling scores from five separately trained models is not meaningful for a ranking metric.

**Baselines.** Two baselines that use no image information were evaluated on the same outer folds. The prevalence baseline always predicts the most frequent type in the training data. The random baseline samples types at random according to their training frequencies, averaged over 200 draws.

### 2.3 Engineered features and random forest

**Features.** Hand-designed features capture only what their designer thinks to include. To build a broader set, Claude (Opus 5.5) was used to help brainstorm and implement candidate features. All features were computed only on the Pokémon's own pixels, using the transparency (alpha) channel as a mask. The 1,832 features fall into five groups (Table 2).

- **Color** features describe which hues are present and how vivid they are: an 18-bin hue histogram (20° per bin) over saturated pixels, the share of saturated pixels, saturation statistics, the average hue, and the mean and standard deviation of each RGB channel.
- **Intensity** features describe brightness only, using the grayscale image: an 8-bin brightness histogram, mean and standard deviation, and the share of very dark and very light pixels.
- **Shape** features describe the silhouette: aspect ratio, compactness measures such as solidity and circularity, the roughness of the outline, the number of pieces and holes, and Hu's seven moment invariants (Hu, 1962), which summarize a shape independently of its position, size and rotation.
- **Texture** features describe surface detail: a histogram of uniform local binary patterns (Ojala et al., 2002), which encode small-scale patterns such as spots, stripes and flat regions, and the density of edges inside the body, excluding the outline.
- **HOG** features are described below.

**Table 2. Engineered feature groups.**

| Group | Features | What it captures |
|---|---|---|
| Color | 29 | Hue distribution, saturation, RGB channel statistics |
| Intensity | 12 | Brightness distribution (grayscale) |
| Shape | 16 | Silhouette geometry, Hu moments |
| Texture | 11 | Local binary patterns, interior edge density |
| HOG | 1,764 | Edge directions at each position of a 64 × 64 grayscale image |
| **Total** | **1,832** | |

HOG (Dalal & Triggs, 2005) makes up most of the features. It describes which edge directions occur at each position of a grid laid over the image. Because Pokémon face different directions and take different poses in their artwork, even Pokémon of the same type rarely have similar edges at the same grid positions, so HOG was expected to carry little type information. HOG was therefore reduced with principal component analysis (PCA) before entering the forest. The PCA was fit inside the modeling pipeline, so it only ever saw training data.

**Model and hyperparameter search.** We used a random forest classifier (Breiman, 2001) with 500 trees. Each tree was trained with `class_weight="balanced_subsample"`, which weights Pokémon of rare types more heavily to counter the imbalance. Four hyperparameters were tuned by grid search:

- the fraction of features considered at each split (square root, 10%, 30%);
- the minimum number of Pokémon per leaf (1, 3, 5);
- the maximum tree depth (15, unlimited);
- the number of HOG principal components (25, 50, 100).

This gives 54 combinations. Settings were ranked by inner-CV macro-AP rather than F1. With 18 types, the forest's predicted probabilities are small, and F1 at a fixed threshold ranked the settings poorly. The decision threshold was then chosen separately from the inner out-of-fold predictions of the selected setting, over a grid from 0.02 to 0.60.

Hyperparameter selection was repeated within each outer fold. There is therefore not a single best set of hyperparameters: each outer fold can select different ones. This is intended, because nested cross-validation evaluates the whole procedure (tuning plus training), not one fixed model. The selected settings are listed in Table A1. Most folds chose a minimum leaf size of 1 and 25–50 HOG components.

**Variants.** To measure the role of color, three versions of the forest were trained with the same procedure:

- *full*, with all five groups;
- *grayscale*, with the color group removed, so that the remaining features depend only on brightness or the silhouette;
- *color only*, with just the 29 color features.

### 2.4 Convolutional neural network

The CNN used the same nested cross-validation structure as the random forest (Section 2.2), so this section focuses on the network itself. With only 1,025 images, there is not enough data to train a good CNN from scratch. Transfer learning was used instead, starting from ResNet-18 (He et al., 2016) pretrained on ImageNet (Deng et al., 2009). ImageNet contains over a million photographs in 1,000 categories, ranging from everyday objects such as coffee mugs and pencils to vehicles and, most relevant here, animals such as dogs and birds, which share many characteristics with Pokémon. The pretrained network has therefore already learned general visual features such as edges, textures and shapes. ResNet's defining feature is its skip connections, which add each block's input to its output. This makes deep networks much easier to train. The final layer, which chose among the 1,000 ImageNet classes, was replaced with a new layer that outputs 18 numbers, one per Pokémon type. Because a Pokémon can have two types, each output is passed through its own sigmoid function to give an independent probability between 0 and 1. A softmax would instead force the probabilities to compete for a single type.

**Input preprocessing.** The images had to be reformatted to match what ResNet-18 was trained on. Claude (Opus 5.5) helped with this step. Each image was composited onto a white background, cropped to the Pokémon, padded to a square with a 5% margin, and resized to 224 × 224 pixels. Pixel values, originally integers from 0 to 255, were scaled to the range 0 to 1 and then normalized as (value − mean) / std for each color channel, using the ImageNet means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225) for red, green and blue. This puts the inputs on the same scale as the images the network was pretrained on.

**Grayscale images.** Grayscale versions were computed as a weighted sum of the color channels, 0.2125 R + 0.7154 G + 0.0721 B, which reflects how bright each color appears to the human eye. Since ResNet expects three input channels, the single gray channel was copied three times. The same formula was used for the random forest's grayscale features, so the color experiments of the two models are comparable.

**Training.** All layers of the network were fine-tuned, not only the new output layer. The pretrained layers used a learning rate of 1 × 10⁻⁴ and the new layer 1 × 10⁻³, so that the pretrained features were adjusted only gently while the randomly initialized layer could learn quickly. Training used the AdamW optimizer (weight decay 1 × 10⁻⁴) with a cosine learning-rate schedule and a batch size of 32. The loss was binary cross-entropy, with each type's positive examples weighted by its ratio of negative to positive examples, so that mistakes on rare types such as Ice counted more heavily. The weights were updated using the three inner training folds. After each epoch, macro-AP was computed on the inner validation fold. Training ran for at most 30 epochs and stopped early when validation macro-AP had not improved for 6 epochs, and the weights from the best epoch were kept. The decision threshold was chosen on the same validation fold, over a grid from 0.05 to 0.95. The final model was not retrained on the training and validation data combined. The outer test fold was used only to score the model.

**Augmentation.** To make the most of the small training set, each training image was randomly altered every time it was used. The alterations were a horizontal flip, a rotation of up to ±10°, a shift of up to ±5%, and a zoom of 90–110%. These changes alter a Pokémon's pose and position but not its type. No color jitter was applied, so that color information was left unchanged and the color experiment remained clean.

**Variants.** Two networks were trained per outer fold: a *color* model on the color images, and a *grayscale* model trained and tested on grayscale images. The color model was also evaluated on grayscale versions of its test images, without retraining. This third condition shows how much a network trained with color depends on it when color is taken away.

### 2.5 Statistical analysis and software

**Paired comparisons.** Because both models were evaluated on the same folds, they were compared using the difference in pooled macro-F1 on the same Pokémon. Uncertainty was estimated with a cluster bootstrap. In each of 2,000 resamples, the 540 evolution chains were sampled with replacement, and macro-F1 was recomputed for both models on the resampled Pokémon. Whole chains were resampled because relatives are not independent observations. The 95% confidence interval is the 2.5th to 97.5th percentile of the resampled differences.

**Feature-group importance.** The contribution of each feature group to the random forest was measured with grouped permutation importance. On each outer test fold, all features in one group were shuffled together across Pokémon, which breaks their link to the labels while keeping the other groups intact, and the resulting drop in macro-F1 was recorded. This was repeated 10 times per group and fold and averaged. Shuffling whole groups, rather than single features, avoids underestimating groups whose features are correlated with each other.

**Software and hardware.** All analyses were carried out in Python, using scikit-learn (Pedregosa et al., 2011) for cross-validation and the random forest, scikit-image for feature extraction, and PyTorch (Paszke et al., 2019) with torchvision for the CNN. The CNN was trained on a GPU (Apple silicon, MPS backend), taking about 1–1.5 minutes per fold. GPU training is not perfectly deterministic, so retraining gives slightly different results. The code to reproduce all results is available at **[CHECK: GitHub link]**.

**Use of AI tools.** Claude (Anthropic, Opus 5.5) was used to:

- brainstorm and implement the engineered features;
- implement the CNN preprocessing;
- assist with code implementation and creating figures

All design decisions and results were from myself.

---

## 3. Results

### 3.1 Overall performance

Both models performed far above the two baselines (Table 3; Figure 3). The baselines reached a macro-F1 of only 0.015 (prevalence) and 0.084 (random).

- **Color CNN (best model):** macro-F1 0.323 (fold mean 0.315 ± 0.029 SD) and macro-AP 0.333. It predicted the exact set of types for 10.3% of Pokémon and at least one correct type for 52.5%.
- **Full random forest:** macro-F1 0.241 (0.240 ± 0.030) and macro-AP 0.269. Its exact-match rate was much lower, at 3.8%, although it got at least one type right for 48.8% of Pokémon.

The forest's low exact-match rate follows from its thresholds. These were low (0.02–0.12), so it usually predicted two types, which adds a wrong type for every single-type Pokémon. The fold-to-fold standard deviation of macro-F1 was about 0.03 for every model.

**Table 3. Performance under nested cross-validation (pooled over all 1,025 Pokémon).**

| Model | Micro-F1 | Macro-F1 (fold mean ± SD) | Macro-AP (fold mean) | Exact match | ≥ 1 correct |
|---|---|---|---|---|---|
| Prevalence baseline | 0.120 | 0.015 | – | 7.2% | 15.0% |
| Random baseline | 0.092 | 0.084 | – | 1.8% | 13.7% |
| RF grayscale | 0.202 | 0.151 (0.147 ± 0.028) | 0.177 | 1.7% | 33.6% |
| RF color only | 0.288 | 0.240 (0.240 ± 0.024) | 0.260 | 3.3% | 47.6% |
| RF full | 0.298 | 0.241 (0.240 ± 0.030) | 0.269 | 3.8% | 48.8% |
| CNN grayscale | 0.239 | 0.230 (0.217 ± 0.029) | 0.233 | 4.6% | 36.4% |
| CNN color | **0.354** | **0.323 (0.315 ± 0.029)** | **0.333** | **10.3%** | **52.5%** |
| CNN color, tested on grayscale | 0.203 | 0.175 (0.168 ± 0.014) | – | 4.8% | 29.9% |

*Figure 3: `fig2_model_comparison`.*

### 3.2 Paired comparison of the two models

The color CNN outperformed the full random forest in all five outer folds (Figure 4). The fold-level gaps ranged from 0.009 (fold 4) to 0.107 (fold 1). Over all Pokémon, the difference in macro-F1 was +0.082 (95% CI 0.056 to 0.107; Table 4). Without color, the grayscale CNN outperformed the grayscale forest in four of five folds, by +0.079 (0.054 to 0.102).

**Table 4. Paired differences in pooled macro-F1, with 95% cluster-bootstrap intervals (2,000 resamples of evolution chains).**

| Comparison | Difference | 95% CI |
|---|---|---|
| CNN color − RF full | +0.082 | [0.056, 0.107] |
| CNN grayscale − RF grayscale | +0.079 | [0.054, 0.102] |
| CNN grayscale − RF full | −0.011 | [−0.037, 0.016] |
| RF full − RF grayscale | +0.090 | [0.068, 0.111] |
| CNN color − CNN grayscale | +0.093 | [0.065, 0.118] |
| RF full − RF color only | +0.001 | [−0.020, 0.021] |

*Figure 4: `fig3_paired_folds`.*

### 3.3 Contribution of color

- **Both models lost a similar amount without color.** For the forest, macro-F1 fell from 0.241 to 0.151, a difference of 0.090 [0.068, 0.111]. For the CNN, it fell from 0.323 to 0.230, a difference of 0.093 [0.065, 0.118].
- **The color-trained CNN did worse on grayscale test images (0.175) than the CNN trained on grayscale (0.230).**
- **Nearly all of the forest's performance came from color.** The forest using only the 29 color features (0.240) performed the same as the forest using all 1,832 features (0.241); the difference was +0.001 [−0.020, 0.021].
- **The grayscale CNN matched the full forest.** Using no color at all, it scored 0.230, statistically indistinguishable from the full forest with color (difference −0.011 [−0.037, 0.016]).

### 3.4 Feature-group importance

Grouped permutation importance confirmed the forest's dependence on color (Figure 5).

- **Full forest:** shuffling the color group reduced macro-F1 by 0.118. The other groups mattered far less: intensity 0.026, shape 0.019, HOG 0.007, texture 0.006. Although HOG made up 96% of the features, it contributed almost nothing, and its variability across folds (SD 0.019) exceeded its mean.
- **Grayscale forest:** without color, intensity became the most important group (0.042), followed by shape (0.026), HOG (0.018) and texture (0.014).

*Figure 5: `fig6_group_importance`.*

### 3.5 Per-type performance

Performance varied widely across types (Figure 6; Table A2).

- **Color CNN, best and worst types:** best on Grass (F1 0.64), Flying (0.52), Water (0.50) and Fire (0.49); worst on Psychic (0.17), Ground (0.18) and Fighting (0.19).
- **Color CNN tested on grayscale images:** the color-associated types collapsed:
  - Fire fell from 0.49 to 0.00;
  - Grass from 0.64 to 0.03;
  - Poison from 0.21 to 0.04;
  - Water from 0.50 to 0.15.

  Flying (0.46) and Normal (0.30) were almost unaffected.
- **Grayscale CNN:** Flying (0.47) and Ghost (0.32) were recognized about as well as with color.
- **Types only the CNN learned:** the full forest never correctly predicted Ghost or Fighting (F1 0.00), whereas the color CNN reached 0.31 and 0.19.
- **Types where the forest did better:** the forest outperformed the CNN on some color-defined types, such as Ice (0.32 for the full forest and 0.36 for the color-only forest, vs. 0.22) and Poison (0.33 vs. 0.21).

*Figure 6: `fig5_color_dependence` (or `fig4_per_type_heatmap`).*

---

## 4. Discussion

### 4.1 Interpretation

Both hypotheses were supported. The CNN outperformed the random forest by about 0.08 macro-F1, consistently across folds, and removing color cost both models about 0.09.

**The forest is essentially a color classifier.** Its performance with 29 color features equals its performance with all 1,832, and its shape, texture and HOG features add almost nothing. The hand-designed features apparently fail to capture the shape information that does exist in the images. HOG compares edges position by position, so a Pokémon facing left and one facing right look different to it even if their body plans are similar. The global silhouette measures, on the other hand, are too coarse to distinguish, for example, a wing from a fin.

**The CNN learns from shape, but takes the color shortcut when it can.** Without color, the CNN still matched the full forest. Its learned features therefore capture type-relevant shape information that the engineered features miss, such as wings for Flying and the ghostly forms of Ghost types. The color-trained CNN, however, performed worse on grayscale images than a network trained on grayscale from the start. Given the choice, it relied on color and underused the shape cues it could otherwise have learned. This is consistent with shortcut learning (Geirhos et al., 2020).

**Types differ in how they can be recognized.** The per-type results suggest three kinds of types:

- **Color-defined types** (Fire, Grass, Water) are recognized well with color and poorly without it.
- **Shape-defined types** (Flying, Ghost) depend little on color and are learned mainly by the CNN.
- **Lore-defined types** (Psychic, Ground, Fighting) are hard for both models. They are defined more by a Pokémon's in-game abilities than by its appearance, which places a ceiling on how well any image model can predict them.

The forest's advantage on Ice and Poison fits this picture. These types have distinctive palettes (pale blue, purple), which the color features measure directly.

### 4.2 Limitations

- **Look-alikes that aren't related.** Grouping by evolution chain keeps relatives apart, but it cannot separate unrelated Pokémon that were designed to resemble each other, such as the Paradox Pokémon (e.g., Iron Moth and Volcarona). Some information may therefore still leak between training and test sets.
- **Changing art style.** The style of official artwork has changed across the nine generations, which adds variation unrelated to type.
- **Limited model exploration.** Only one CNN architecture was tested, with little hyperparameter tuning. The CNN was not retrained on its validation data after early stopping, so it was trained on about 25% less data than the forest. GPU training is not perfectly reproducible.
- **Permutation importance on test folds.** The importance was computed on the outer test folds. It describes the fitted models and was not used for any selection, but it is not independent of the reported performance.
- **Forest threshold at the edge of its grid.** In some folds the threshold reached the bottom of its grid (0.02), meaning the forest almost always predicted two types. This lowers its exact-match rate and suggests that its probability scores are poorly calibrated.

### 4.3 Future work

- **Drop HOG.** HOG made up most of the random forest's features but contributed the least. Because of the time needed to rerun the models, it was kept in this study. Removing it would make training much faster with little expected loss.
- **Try other model families,** such as gradient-boosted trees (e.g., XGBoost).
- **Visualize where the CNN looks.** Grad-CAM (Selvaraju et al., 2017) would show which image regions the CNN uses, for example whether it attends to wings for Flying types.
- **Reduce the color shortcut.** Training the CNN with color-jitter augmentation, or with a mix of color and grayscale images, could make it rely more on shape.
- **Try other architectures** and pretrained models.

### 4.4 Conclusion

Pokémon types can be predicted from official artwork well above chance, but far from perfectly. The best model, a fine-tuned ResNet-18, reached a macro-F1 of 0.323 and identified at least one correct type for about half of all Pokémon. The CNN outperformed a random forest on engineered features with and without color, supporting the first hypothesis. Removing color cost both models about 0.09 macro-F1, supporting the second. Color drives most of the predictive signal, the forest relies on it almost entirely, and the CNN learns useful shape information but still favors color when it is available.

---

## References

- Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.
- Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *CVPR*.
- Deng, J., et al. (2009). ImageNet: A large-scale hierarchical image database. *CVPR*.
- Geirhos, R., et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
- Hu, M.-K. (1962). Visual pattern recognition by moment invariants. *IRE Transactions on Information Theory*, 8(2), 179–187.
- Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE TPAMI*, 24(7), 971–987.
- Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS*.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
- PokéAPI. https://pokeapi.co
- Selvaraju, R. R., et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*. *(Keep only if Grad-CAM is mentioned; it is, in 4.3.)*
- Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. *BMC Bioinformatics*, 7, 91.
- Opus 5.5

## Appendix (does not count toward the page limit)

- **Table A1.** Selected settings per outer fold (`figures/tables/selected_settings`): forest hyperparameters, CNN best epoch, and thresholds.
- **Table A2.** Per-type F1 for all models (`figures/tables/per_type_f1`).
- Optional figures: `fig7_threshold_curves`, `fig8_cnn_training`, `fig10_confusion`, `fig4_per_type_heatmap`, `fig9_examples`.
