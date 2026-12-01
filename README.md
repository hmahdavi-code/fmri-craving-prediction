# fMRI Drug Cue Reactivity — Craving Prediction

Python software for voxel-level functional MRI activity-based prediction of methamphetamine craving and cue category.

**Publication:** Mahdavi-Doost H, Soleimani G, Lim KO, Ekhtiari H. *Craving Prediction From fMRI Drug Cue Reactivity in Methamphetamine Use Disorder: A Parsimonious Neurobiological Model.* **Brain and Behavior** (2025). [doi:10.1002/brb3.70991](https://doi.org/10.1002/brb3.70991).

## Overview

The analysis uses block-specific fMRI GLM beta coefficients from a drug-cue-reactivity paradigm with eight alternating neutral/drug blocks per participant and a subjective craving score from 1 to 4 following each block. The processing steps are:

1. Load development and participant-held-out voxel-feature matrices derived from first-level GLM beta coefficients, checking block ordering and rating alignment.
2. Compare feature-selection methods (PCA or ANOVA) with multivariate linear regression, Ridge, Lasso, Elastic Net, Random Forest, XGBoost, and support vector regression using participant-grouped five-fold grid search.
3. Predict craving intensity with **PCA (100 components) + linear regression**.
4. Differentiate low (1) from high (4) craving with **PCA (50 components) + linear regression**.
5. Differentiate drug (1) from neutral (0) cue blocks with **PCA (100 components) + linear regression**.
6. Evaluate model performance using participant-grouped development folds, an independent participant-held-out dataset, and label-permutation analyses.
7. Project linear-model coefficients from PCA to voxel space; summarize coefficients by the Brainnetome atlas and generate visualizations.

Low-variance feature filtering (threshold `0.001`), mean centering, PCA/ANOVA selection, and regression are applied in an sklearn pipeline, fitting each transformation on training data. Grouped validation keeps blocks from the same participant together.

The primary outcome is prediction of subjective craving, not clinical diagnosis. Regional coefficient maps represent predictive model contributions and are not causal effects.

## Project structure

```text
scripts/
  01_prepare_data.py          Inspect or assemble block-level feature matrices
  02_model_comparison.py      PCA/ANOVA × seven-regressor GridSearchCV
  03_craving_regression.py    Continuous craving regression and held-out evaluation
  04_extreme_craving.py       High/low craving classification and ROC metrics
  05_cue_type.py              Drug/neutral cue classification
  06_permutation_test.py      Permutation test for each prediction task
  07_voxel_weights.py        PCA coefficient back-projection
  08_brainnetome_maps.py     Brainnetome region summary and NIfTI signature
  09_figures.py              ROC, permutation, and region plots
  10_supplementary.py        Descriptive ratings, held-out paired plots, t-SNE
  11_statistics.py           Participant bootstrap CIs, null distributions and effects
  12_brain_signature_display.py  Normalized NIfTI and axial-slice visualization
src/
  journal_pipeline.py        Shared input, models, metrics, and utilities
tests/
  test_pipeline.py           Unit tests
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest -q
```

## Input format

The primary input is a MATLAB v7.3 HDF5 file, `data_total.mat`, containing `data_in` and `data_out`. After transposition, each array has one **cue block per row**, original voxel-beta features in all columns except the last, and the craving score (1–4) in the final column. The analysis requires **eight sequentially ordered blocks per participant**, starting with neutral and alternating with drug cues. Development and held-out datasets must contain disjoint participants. `data_in` and `data_out` are treated as an existing split.

Inspect inputs:

```bash
python scripts/01_prepare_data.py --mat /path/to/data_total.mat
```

To assemble the two arrays from already extracted per-block voxel vectors, supply a private CSV manifest with columns `subject,block,split,craving,feature_file`, where `split` is `development` or `test`, `block` is 1–8, and each `feature_file` is a `.npy` file containing one flattened voxel-beta vector:

```bash
python scripts/01_prepare_data.py --manifest /path/to/block_manifest.csv --output /private/path/data_total.mat
```

The voxel vectors must all use the **same feature order**. Input data, voxel vectors, masks, and generated result files are not distributed in this source-code repository.

## Run the analyses

Run the numbered Python scripts below in order. The full model grid and permutation analyses may require substantial computation. Atlas mapping is a separate step requiring an aligned mask and atlas.


```bash
# Model comparison: full model and feature-selector grids (computationally intensive)
python scripts/02_model_comparison.py --mat /path/to/data_total.mat --methods pca anova --folds 5

# Main craving prediction and independent test evaluation
python scripts/03_craving_regression.py --mat /path/to/data_total.mat

# Extreme-craving classification
python scripts/04_extreme_craving.py --mat /path/to/data_total.mat

# Drug versus neutral cue classification
python scripts/05_cue_type.py --mat /path/to/data_total.mat

# Permutation distributions (1,000 label permutations per task)
python scripts/06_permutation_test.py --mat /path/to/data_total.mat --task regression --permutations 1000
python scripts/06_permutation_test.py --mat /path/to/data_total.mat --task extreme --permutations 1000
python scripts/06_permutation_test.py --mat /path/to/data_total.mat --task cue --permutations 1000

# Coefficient and atlas summaries
python scripts/07_voxel_weights.py --mat /path/to/data_total.mat
python scripts/08_brainnetome_maps.py --weights outputs/voxel_coefficients.csv \
    --mask /path/to/feature_order_mask.nii.gz --atlas /path/to/brainnetome_246.nii.gz

# Diagnostic and supplementary plots
python scripts/09_figures.py
python scripts/10_supplementary.py --mat /path/to/data_total.mat --tsne

# Participant-bootstrap intervals, permutation summaries, and effect sizes
python scripts/11_statistics.py --out outputs --bootstraps 2000

# Spatial visualization requires the existing aligned coefficient image
python scripts/12_brain_signature_display.py \
    --signature outputs/activity_signature.nii.gz \
    --reference /path/to/aligned_T1_reference.nii.gz --out outputs
```

`08_brainnetome_maps.py` requires the **exact original feature-to-voxel mapping**: an image mask whose nonzero voxels in NumPy indexing order correspond to the MATLAB feature columns, plus a Brainnetome label image resampled to the same space and affine. It checks geometry and feature count before writing a NIfTI signature or parcel table. The `--tsne` option is an exploratory unsupervised visualization.

## Outputs

Scripts write local tables and figures under `outputs/`, including grid-search summaries, development/held-out predictions, evaluation metrics, participant-bootstrap confidence intervals, empirical permutation p-values, descriptive effect sizes, voxel coefficients, atlas averages, ROC curves, and supplementary visualizations. They are excluded from version control.

## Evaluation notes

The three prediction tasks share a subject-level development/held-out split; hyperparameter searches are confined to the development dataset. The primary results reported in the associated publication use the paper's analysis and cohort. Running code against a different input extract or changed settings can produce different numerical estimates.

Permutation tests evaluate a **fixed model** using participant-level craving-rating trajectory exchange for regression and cue tasks; the extreme-craving analysis exchanges the complete rating trajectories before selecting extreme observations. The classification threshold for high/low craving is chosen from development out-of-fold predictions and held fixed for the held-out evaluation.

## Citation

Mahdavi-Doost H, Soleimani G, Lim KO, Ekhtiari H. *Craving Prediction From fMRI Drug Cue Reactivity in Methamphetamine Use Disorder: A Parsimonious Neurobiological Model.* Brain and Behavior. 2025;15:e70991. https://doi.org/10.1002/brb3.70991

## Statistical summaries

`11_statistics.py` calculates participant-cluster bootstrap 95% confidence intervals for held-out RMSE, MAE, Pearson correlation, accuracy, precision and AUC metrics where applicable. It summarizes each permutation distribution using an empirical one-sided p-value (higher score is better), a descriptive Cliff-style dominance effect size relative to the null samples, and a Shapiro–Wilk diagnostic of the null distribution. These are distribution summaries; permutation p-values are not derived from a parametric t-test. Statistical power depends on a separate, explicitly specified hypothesis and sampling model and is not inferred from the available model-score files alone.

`12_brain_signature_display.py` provides coefficient-map slice visualization and a configurable display scalar. Visualization scalars do not change the fitted model and are not inferential statistics.
