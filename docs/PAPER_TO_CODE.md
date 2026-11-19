# Paper-to-code crosswalk

Paper: Mahdavi-Doost et al., *Brain and Behavior* (2025), DOI: 10.1002/brb3.70991.

| Paper method | Recovered script | Reconstructed implementation | Notes |
|---|---|---|---|
| Voxel variance filter <0.001, mean centering, PCA 100, linear regression | `Reg_corrected.py` | `core.py`, `analysis.py` | Published final model; rebuilt for grouped CV |
| PCA versus ANOVA; grid search of linear, Ridge, Lasso, Elastic Net, Random Forest, XGBoost | `activation_tuning.py` (PCA only; also includes SVR) | `analysis.model_comparison` | ANOVA branch reconstructed; nested grouped tuning used instead of selecting on evaluation folds |
| Subject-level 5-fold CV | `Reg_corrected.py` | `analysis.grouped_cv` | Subject IDs must come from actual metadata |
| Label permutation (paper reports 1,000) | `Reg_corrected.py` (200 iterations) | `analysis.permutation_test` | Subject-level sequence permutation, not exact historical procedure |
| Extreme craving 1 vs 4, PCA 50, threshold selection | `clf_corrected.py` | `analysis.binary_cv` | Fixed threshold 2.5 prevents test-label threshold leakage; not exact published F1-tuned threshold |
| Drug versus neutral, PCA 100, linear regression threshold 0.5 | `type_reg.py`; `type_classify.py` (SVC variant) | `analysis.binary_cv` | Use cue_type column, not inferred block parity |
| PCA-to-voxel back projection (VB) | `Reg_brain_map_kfold.py` | `core.voxel_weights` | Reconstructed to restore zero weights at variance-filtered voxels |
| Brainnetome 246-region summary | Not recovered | `atlas.aggregate_atlas` | Requires correctly aligned atlas label vector; no atlas data supplied |
| Voxel bootstrap/significance | `Reg_sig.py` | `stats.bootstrap_sign_summary` | Descriptive sign scores only; **not** formal voxelwise p-values |
| AFNI preprocessing, GLM beta extraction | Not recovered | Not implemented | Paper describes operations but does not supply exact executable preprocessing commands |
| Holdout 11 subjects | `.mat` data_in/data_out in original scripts | Not automated | Subject IDs, block metadata, and actual holdout data required |

## Unresolved provenance and methodology
- Original code and publication methods do not align in all details (e.g. 200 vs 1,000 permutations).
- `clf_corrected.py` references undefined `y_permuted`, and its post-filter grouping assumes 8 retained blocks per participant.
- `Reg_brain_map_kfold.py` shuffles group labels per row, risking leakage.
- The original permutation labels are shuffled per block, not subject-wise.
- The original `Reg_corrected.py` computes `sqrt(MAE)`, not MAE, in its MAE helper.
- `activation_tuning.py` chooses best hyperparameters before cross_val_predict on all data, which can optimistically bias performance.
- The paper states 69 enrolled, 18 excluded, 11 held out, approximately 40 for model fitting; no raw data are included.
- Paper regional coefficients are exploratory, and voxelwise multiple-comparisons correction was not applied to those reported maps.
- Do not assert reproduction of numerical Tables 1–3 until authorized data and the original analysis environment are available and audited.
