"""Summarize participant-held-out performance and empirical permutation distributions."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import shapiro
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             accuracy_score, precision_score, roc_auc_score,
                             average_precision_score)


def participant_bootstrap(df, scorer, n=2000, seed=42):
    """Cluster bootstrap: draw participants with replacement, retaining their blocks."""
    rng = np.random.default_rng(seed)
    subjects = df.subject.unique()
    blocks = {s: df.loc[df.subject == s] for s in subjects}
    sampled = []
    for _ in range(n):
        ids = rng.choice(subjects, size=len(subjects), replace=True)
        sample = pd.concat([blocks[s] for s in ids], ignore_index=True)
        score = scorer(sample)
        if np.isfinite(score):
            sampled.append(float(score))
    return np.asarray(sampled)


def safe_auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else np.nan


def pearson(df, target, score):
    return float(np.corrcoef(df[target], df[score])[0, 1]) if df[target].nunique() > 1 and df[score].std() > 0 else np.nan


def task_metrics(task, df, threshold):
    if task == 'regression':
        return {
            'rmse': lambda d: np.sqrt(mean_squared_error(d.craving, d.prediction)),
            'mae': lambda d: mean_absolute_error(d.craving, d.prediction),
            'pearson_r': lambda d: pearson(d, 'craving', 'prediction')
        }
    target, positive = ('actual_craving', 4) if task == 'extreme' else ('cue_type', 1)
    return {
        'accuracy': lambda d: accuracy_score(d[target] == positive, d.score > threshold),
        'precision': lambda d: precision_score(d[target] == positive, d.score > threshold, zero_division=0),
        'roc_auc': lambda d: safe_auc(d[target] == positive, d.score),
        'pr_auc': lambda d: average_precision_score(d[target] == positive, d.score) if d[target].nunique() == 2 else np.nan
    }


def summarize_prediction(task, f, n, seed):
    df = pd.read_csv(f)
    if 'subject' not in df:
        raise ValueError(f'{f}: subject IDs are required for participant-level bootstrap')
    if task == 'extreme':
        metrics = pd.read_csv(f.parent / 'extreme_metrics.csv')
        cutoff = float(metrics.loc[metrics.split == 'heldout', 'threshold'].iloc[0])
    elif task == 'cue':
        cutoff = .5
    else:
        cutoff = np.nan
    rows = []
    for name, fn in task_metrics(task, df, cutoff).items():
        observed = float(fn(df))
        boot = participant_bootstrap(df, fn, n=n, seed=seed)
        rows.append(dict(task=task, metric=name, estimate=observed,
                         ci_low=float(np.percentile(boot, 2.5)) if len(boot) else np.nan,
                         ci_high=float(np.percentile(boot, 97.5)) if len(boot) else np.nan,
                         n_participants=df.subject.nunique(), n_blocks=len(df),
                         valid_bootstrap_samples=len(boot)))
    return rows


def permutation_summary(path):
    tab = pd.read_csv(path)
    obs = tab.loc[tab.kind == 'observed', 'score'].to_numpy(dtype=float)
    null = tab.loc[tab.kind == 'permuted', 'score'].dropna().to_numpy(dtype=float)
    if len(obs) != 1 or len(null) < 1:
        raise ValueError(f'Expected one observed score and >=1 permutation in {path}')
    observed = obs[0]
    # All tasks encode higher score as better: regression is negative stratified RMSE.
    p = (1 + np.count_nonzero(null >= observed)) / (1 + len(null))
    delta = (np.count_nonzero(observed > null) - np.count_nonzero(observed < null)) / len(null)
    # Shapiro-Wilk is intended for sampling distributions; report only as a diagnostic.
    shapiro_p = float(shapiro(null[:5000]).pvalue) if len(null) >= 3 else np.nan
    return dict(task=path.stem.replace('permutation_', ''),
                observed_score=float(observed),null_mean=float(null.mean()),
                null_ci_low=float(np.percentile(null, 2.5)),
                null_ci_high=float(np.percentile(null, 97.5)),
                null_std=float(null.std(ddof=1)) if len(null)>1 else np.nan,
                empirical_p_one_sided=float(p),
                descriptive_cliffs_delta_observed_vs_null=float(delta),
                null_shapiro_p=float(shapiro_p),n_permutations=len(null))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('outputs'))
    p.add_argument('--bootstraps', type=int, default=2000)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.bootstraps <= 0: p.error('bootstraps must be positive')
    a.out.mkdir(parents=True, exist_ok=True)
    prediction_files = {'regression': 'regression_heldout_predictions.csv',
                        'extreme': 'extreme_heldout_predictions.csv',
                        'cue': 'cue_heldout_predictions.csv'}
    estimates = []
    for task, filename in prediction_files.items():
        f = a.out / filename
        if f.exists():
            estimates.extend(summarize_prediction(task, f, a.bootstraps, a.seed))
    if estimates:
        pd.DataFrame(estimates).to_csv(a.out / 'heldout_bootstrap_intervals.csv', index=False)
        print(pd.DataFrame(estimates).to_string(index=False))
    comparisons = [permutation_summary(p) for p in sorted(a.out.glob('permutation_*.csv'))]
    if comparisons:
        pd.DataFrame(comparisons).to_csv(a.out / 'permutation_inference.csv', index=False)
        print(pd.DataFrame(comparisons).to_string(index=False))
    if not estimates and not comparisons: raise SystemExit('No existing prediction or permutation results found')

if __name__ == '__main__': main()
