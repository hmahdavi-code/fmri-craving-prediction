# fMRI Craving Prediction

Research software for machine-learning-based prediction of subjective craving from task-based fMRI drug cue reactivity data in individuals with methamphetamine use disorder.

## Associated Publication

Mahdavi-Doost et al. (2025). **Craving Prediction From fMRI Drug Cue Reactivity in Methamphetamine Use Disorder: A Parsimonious Neurobiological Model.** *Brain and Behavior*.

DOI: [10.1002/brb3.70991](https://doi.org/10.1002/brb3.70991)

## Overview

This repository provides a modular implementation of computational methods associated with the published study, including:

- Machine-learning-based craving prediction
- Principal component analysis (PCA)
- Predictive model comparison
- Participant-level cross-validation
- Permutation-based statistical evaluation
- Classification of high and low craving states
- Classification of drug-related and neutral cues
- Model-weight interpretation

## Repository Structure

- `src/craving_fmri/`: Core computational modules.
- `docs/`: Methodological and implementation documentation.
- `examples/`: Synthetic datasets and demonstration workflows.
- `tests/`: Automated software tests.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[full]'
python examples/make_synthetic.py
python -m pytest -q
craving-fmri --data examples/synthetic_blocks.csv --task regression --components 4 --output results/demo
craving-fmri --data examples/synthetic_blocks.csv --task compare --quick --folds 5
```

## Input Format

The command-line interface accepts CSV files containing:

- `subject_id`: Participant identifier
- `craving`: Craving rating (1–4)
- `cue_type`: Cue category (0 = neutral, 1 = drug)
- `voxel_0`, `voxel_1`, ...: Neuroimaging features

Each row represents a task block. Blocks should be consistently ordered within each participant for sequence-based permutation analyses.

## Available Analyses

```bash
craving-fmri --data YOUR_DATA.csv --task regression --components 100
craving-fmri --data YOUR_DATA.csv --task compare
craving-fmri --data YOUR_DATA.csv --task permutation --permutations 1000
craving-fmri --data YOUR_DATA.csv --task high_low --components 50
craving-fmri --data YOUR_DATA.csv --task cue --components 100
craving-fmri --data YOUR_DATA.csv --task weights --components 100
```

## Reproducibility and Limitations

This implementation is designed to facilitate accessibility, methodological exploration, and reuse across neuroimaging studies.

The software has not been validated to reproduce the exact numerical results reported in the associated publication. The current implementation uses a fixed classification threshold of 2.5 for high and low craving states and includes adaptations to the permutation procedure. Statistical assumptions should be evaluated before inferential use.

Independent holdout data should be excluded from model-weight estimation. Atlas-based regional interpretation requires an appropriately aligned voxel-to-region mapping.

## Data Availability

Clinical and neuroimaging datasets are not distributed with this repository. Synthetic data are provided for demonstration and software testing.

## Citation

If you use this software in your research, please cite the associated publication:

Mahdavi-Doost et al. (2025). Craving Prediction From fMRI Drug Cue Reactivity in Methamphetamine Use Disorder: A Parsimonious Neurobiological Model. *Brain and Behavior*. https://doi.org/10.1002/brb3.70991
