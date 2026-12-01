"""Backproject PCA100 linear-regression coefficients to original voxel feature indices."""
import argparse,sys
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from journal_pipeline import *
p=argparse.ArgumentParser();p.add_argument('--mat',required=True);p.add_argument('--out',default='outputs');p.add_argument('--folds',type=int,default=5);a=p.parse_args()
X,y,_,_=load_mat(a.mat);g=groups(len(y));weights=[]
for tr,te in GroupKFold(n_splits=a.folds).split(X,y,g):
    est=model('pca',LinearRegression(),100);est.fit(X[tr],y[tr]);weights.append(weight_map(est,X.shape[1]))
W=np.vstack(weights);df=pd.DataFrame(dict(voxel_index=np.arange(X.shape[1]),mean_weight=W.mean(axis=0),mean_absolute_weight=np.mean(abs(W),axis=0),positive_fold_fraction=np.mean(W>0,axis=0)))
p=Path(a.out)/'voxel_coefficients.csv';p.parent.mkdir(parents=True,exist_ok=True);df.to_csv(p,index=False)
print('Saved weights',p, 'voxels',len(df))
