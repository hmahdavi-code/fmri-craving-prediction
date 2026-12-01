"""Subject-trajectory label permutations with the fixed paper PCA + Linear Regression models."""
import argparse,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from journal_pipeline import *
p=argparse.ArgumentParser();p.add_argument('--mat',required=True);p.add_argument('--task',choices=['regression','extreme','cue'],default='regression');p.add_argument('--permutations',type=int,default=1000);p.add_argument('--seed',type=int,default=42);p.add_argument('--folds',type=int,default=5);p.add_argument('--out',default='outputs');a=p.parse_args()
X,cr,_,_=load_mat(a.mat);full_groups=groups(len(cr));g=full_groups;y=cr if a.task!='cue' else cues(len(cr));k=50 if a.task=='extreme' else 100
if a.task=='extreme':
    m=np.isin(y,[1,4]);X_full=X.copy();y_full=y.copy();X,y,g=X[m],y[m],g[m]
est=model('pca',LinearRegression(),k)
def stat(yy,pred):
    if a.task=='regression':return -group_stratified_rmse(yy,pred)
    if a.task=='extreme':return classification_metrics(yy,pred,2.5,4)['roc_auc']
    return classification_metrics(yy,pred,0.5,1)['roc_auc']
observed=stat(y,oof(X,y,g,est,a.folds));rows=[dict(permutation=0,score=observed,kind='observed')];rng=np.random.default_rng(a.seed)
for i in range(a.permutations):
    if a.task=='extreme':
        # Permute complete subject rating trajectories *before* selecting extreme blocks.
        perm_full=null_permute_trajectories(y_full,full_groups,rng)
        keep=np.isin(perm_full,[1,4])
        x_eval=X_full[keep]; yp=perm_full[keep]; g_eval=full_groups[keep]
    elif a.task=='cue':
        # Subject-wise random phase reversal keeps four drug and four neutral blocks per run.
        x_eval=X;g_eval=g;yp=y.copy()
        for subject_id in np.unique(g):
            if rng.integers(0,2): yp[g==subject_id]=1-yp[g==subject_id]
    else:
        x_eval=X;g_eval=g;yp=null_permute_trajectories(y,g,rng)
    metric=stat(yp,oof(x_eval,yp,g_eval,est,a.folds));rows.append(dict(permutation=i+1,score=metric,kind='permuted'))
    if (i+1)%10==0: print('permutations',i+1,flush=True)
path=Path(a.out)/f'permutation_{a.task}.csv';save_metrics(rows,path)
p_value=(1+sum(row['score']>=observed for row in rows[1:]))/(a.permutations+1)
print('Observed score',observed,'Permutation p',p_value)
