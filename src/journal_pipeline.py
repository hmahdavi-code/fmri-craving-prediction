"""Voxel-level craving prediction utilities for the 2025 Brain and Behavior analysis."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_regression
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression, Lasso, Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_auc_score, average_precision_score, accuracy_score, precision_score, recall_score, f1_score

BLOCKS = 8

def load_mat(path):
    with h5py.File(path, 'r') as f:
        if 'data_in' not in f or 'data_out' not in f:
            raise KeyError('data_total.mat requires data_in and data_out')
        a = np.asarray(f['data_in']).T
        b = np.asarray(f['data_out']).T
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or a.shape[1] < 2:
        raise ValueError('Input arrays must have identical feature columns followed by craving in last column')
    return a[:, :-1], a[:, -1].astype(float), b[:, :-1], b[:, -1].astype(float)

def groups(n, blocks=BLOCKS):
    if n % blocks: raise ValueError('Expected 8 consecutive rows per participant; supply valid source data')
    return np.repeat(np.arange(n//blocks), blocks)

def cues(n, blocks=BLOCKS):
    if n % blocks: raise ValueError('Expected complete, consecutively ordered eight-block sessions')
    return np.tile([0, 1] * (blocks // 2), n//blocks)

def model(method='pca', estimator=None, n_components=100, variance=0.001):
    steps=[('variance_threshold',VarianceThreshold(threshold=variance)),
           ('scaler',StandardScaler(with_mean=True,with_std=False))]
    if method=='pca': steps.append(('selector',PCA(n_components=n_components, svd_solver='randomized',random_state=42)))
    elif method=='anova': steps.append(('selector',SelectKBest(score_func=f_regression,k=n_components)))
    else: raise ValueError('method must be pca or anova')
    steps.append(('reg',estimator if estimator is not None else LinearRegression()))
    return Pipeline(steps)

def candidates(method):
    # Hyperparameter families and values from activation_tuning.py and the supplementary table.
    from xgboost import XGBRegressor
    nk=[50,100,180,200] if method=='pca' else [2,10,50,100,200,500]
    key='selector__n_components' if method=='pca' else 'selector__k'
    return [
      {'reg':[LinearRegression()], key:nk},
      {'reg':[Ridge()], key:nk, 'reg__alpha':[0.001,0.01,0.1,1,10]},
      {'reg':[Lasso(max_iter=20000)], key:nk,'reg__alpha':[0.01,0.1,0.5,0.9]},
      {'reg':[ElasticNet(max_iter=20000)],key:nk,'reg__alpha':[0.01,0.1,0.5,0.9,1.0], 'reg__l1_ratio':[0.1,0.5,0.9]},
      {'reg':[RandomForestRegressor(random_state=42,n_jobs=1)],key:nk,'reg__n_estimators':[50,100,150], 'reg__max_depth':[None,3,5,7], 'reg__min_samples_split':[2,10]},
      {'reg':[XGBRegressor(objective='reg:squarederror',random_state=42,n_jobs=1)],key:nk,'reg__n_estimators':[50,100,150], 'reg__max_depth':[3,4,5], 'reg__learning_rate':[0.01,0.1,0.2]},
      {'reg':[SVR()],key:nk,'reg__kernel':['linear','rbf'],'reg__C':[0.1,1,10], 'reg__epsilon':[0.01,0.1,0.2]},
    ]

def group_stratified_rmse(y,yp):
    return float(np.mean([np.sqrt(mean_squared_error(y[y==k],yp[y==k])) for k in np.unique(y)]))

def group_stratified_mae(y,yp):
    return float(np.mean([mean_absolute_error(y[y==k],yp[y==k]) for k in np.unique(y)]))

def reg_metrics(y,yp):
    return dict(rmse=float(np.sqrt(mean_squared_error(y,yp))),mae=float(mean_absolute_error(y,yp)),
        stratified_rmse=group_stratified_rmse(y,yp),stratified_mae=group_stratified_mae(y,yp),
        pearson_r=float(np.corrcoef(y,yp)[0,1]) if np.std(y) and np.std(yp) else float('nan'))

def classification_metrics(y,scores,cutoff,positive):
    yb=np.asarray(y)==positive; yp=np.asarray(scores)>cutoff
    d=dict(accuracy=float(accuracy_score(yb,yp)),precision=float(precision_score(yb,yp,zero_division=0)),
        recall=float(recall_score(yb,yp,zero_division=0)),f1=float(f1_score(yb,yp,zero_division=0)))
    d['roc_auc']=float(roc_auc_score(yb,scores)) if len(np.unique(yb))==2 else float('nan')
    d['pr_auc']=float(average_precision_score(yb,scores)) if len(np.unique(yb))==2 else float('nan')
    return d

def choose_threshold(y,scores,positive=4):
    from sklearn.metrics import f1_score
    lo,hi=(1.5,3.5) if positive==4 else (0,1)
    grid=np.linspace(lo,hi,201)
    z=np.asarray(y)==positive
    vals=[f1_score(z,np.asarray(scores)>t,zero_division=0) for t in grid]
    return float(grid[int(np.argmax(vals))])

def oof(X,y,g,est,folds=5):
    return cross_val_predict(est,X,y,groups=g,cv=GroupKFold(n_splits=folds),n_jobs=1)

def weight_map(fitted_pipeline, n_voxels):
    # Zero weights for features discarded by variance filter, preserving feature order.
    sel=fitted_pipeline.named_steps['variance_threshold'].get_support()
    selector=fitted_pipeline.named_steps['selector']
    if not isinstance(selector,PCA): raise ValueError('Voxel back-projection requires PCA')
    reg=fitted_pipeline.named_steps['reg']
    if not hasattr(reg,'coef_'): raise ValueError('Regression coefficients required')
    retained=np.asarray(reg.coef_)@selector.components_
    weights=np.zeros(n_voxels,dtype=float)
    if np.count_nonzero(sel)!=len(retained): raise ValueError('Weight/feature mismatch')
    weights[sel]=retained
    return weights

def save_metrics(rows,path):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(rows).to_csv(p,index=False)

def null_permute_trajectories(y,g,rng):
    """Permute eight-block subject outcome sequences; retain within-subject ordering."""
    subjects=np.unique(g); paths=[np.flatnonzero(g==s) for s in subjects]
    if len({len(p) for p in paths})!=1: raise ValueError('Subject blocks not aligned for trajectory permutation')
    donor=rng.permutation(len(subjects)); out=np.asarray(y).copy()
    for dest,src in enumerate(donor): out[paths[dest]]=np.asarray(y)[paths[src]]
    return out
