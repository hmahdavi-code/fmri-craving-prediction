# fMRI craving prediction — research code archive and reconstruction

Code associated with: **Mahdavi-Doost et al. (2025)**, *Craving Prediction From fMRI Drug Cue Reactivity in Methamphetamine Use Disorder: A Parsimonious Neurobiological Model*, *Brain and Behavior*. DOI: [10.1002/brb3.70991](https://doi.org/10.1002/brb3.70991).

**Status: preliminary research release for review, NOT validated reproduction of published results.**

## Repository layout
- `original_scripts/`: seven original `.py` files recovered from MSI Agate, preserved byte-for-byte. Some are exploratory, require unpublished inputs, or contain bugs. **Do not run blindly.**
- `src/craving_fmri/`: newly reconstructed, more modular implementation of methods described in the paper. These files were **not** the historical scripts used to generate published results.
- `docs/PAPER_TO_CODE.md`: provenance, mapping, gaps, and methodological differences.
- `examples/`: generated synthetic data only; no clinical data.
- `tests/`: small automated checks.

## Quick start (Mac / Linux)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[full]'
python examples/make_synthetic.py
python -m pytest -q
craving-fmri --data examples/synthetic_blocks.csv --task regression --components 4 --output results/demo
craving-fmri --data examples/synthetic_blocks.csv --task compare --quick --folds 5
```

## Input format
The reconstructed command line accepts a CSV with columns `subject_id`, `craving` (1–4), `cue_type` (0 neutral / 1 drug), and `voxel_0`, `voxel_1`, ... . One row is a task block; IDs must reflect true participant identity. Rows should be ordered consistently by block within each participant for sequence permutation. **Use only approved/deidentified data locally.** The synthetic example is unrelated to real participants.

## Analyses
```bash
craving-fmri --data YOUR_APPROVED_DATA.csv --task regression --components 100
craving-fmri --data YOUR_APPROVED_DATA.csv --task compare
craving-fmri --data YOUR_APPROVED_DATA.csv --task permutation --permutations 1000
craving-fmri --data YOUR_APPROVED_DATA.csv --task high_low --components 50
craving-fmri --data YOUR_APPROVED_DATA.csv --task cue --components 100
craving-fmri --data YOUR_APPROVED_DATA.csv --task weights --components 100
```

`compare` is computationally expensive. The rebuilt permutation procedure preserves within-subject craving sequences, but its scientific exchangeability assumptions should be reviewed before inferential use. The reconstructed high/low classifier uses a **fixed 2.5 threshold**, whereas the paper describes F1-optimized thresholds; results will differ. `weights` fits all supplied data, so do not include the independent holdout in model fitting. Brainnetome atlas summarization requires the correctly aligned voxel-to-region mapping, which is not included.

## Reproducibility and data safety
- The actual paper's performance tables are **not** reproduced here; no original `data_total.mat` or participant metadata were supplied.
- The original data preparation, AFNI preprocessing, GLM, holdout partition, figure-generation scripts, and atlas files were not available. See `docs/PAPER_TO_CODE.md`.
- Do not commit MRI data, MATLAB arrays, participant IDs, patient information, or other restricted material. `.gitignore` blocks common data formats, but **manually inspect every file before publishing**.
- Before publishing, confirm University of Minnesota and collaborator permissions and choose an explicit software license.

## Attribution
Original `.py` scripts supplied by the researcher. Reconstructed modules are new implementations drafted from the paper and those scripts; they are clearly separated for provenance.
