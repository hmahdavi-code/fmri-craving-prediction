"""Exploratory uncertainty summaries; no claims of paper-equivalent inference."""
import numpy as np
from statsmodels.stats.multitest import multipletests

def bootstrap_sign_summary(coefficient_samples):
    """Two-sided sign frequencies + BH correction; descriptive, not calibrated p-values."""
    c=np.asarray(coefficient_samples)
    if c.ndim!=2:raise ValueError('Expected bootstrap x features array')
    pos=np.mean(c>=0,axis=0);neg=np.mean(c<=0,axis=0)
    pseudo=np.minimum(1,2*np.minimum(pos,neg))
    return {'mean_weight':c.mean(axis=0),'sign_frequency':np.maximum(pos,neg),
            'sign_based_descriptive_score':pseudo,
            'bh_adjusted_descriptive_score':multipletests(pseudo,method='fdr_bh')[1]}
