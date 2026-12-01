"""Inspect MATLAB features or assemble development/test matrices from a block manifest."""
import argparse,sys
from pathlib import Path
import numpy as np,h5py,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from journal_pipeline import load_mat,groups,cues
p=argparse.ArgumentParser();p.add_argument('--mat',type=Path);p.add_argument('--manifest',type=Path);p.add_argument('--output',type=Path,default=Path('data_total.mat'));a=p.parse_args()
if a.manifest:
    t=pd.read_csv(a.manifest)
    required={'subject','block','split','craving','feature_file'}
    if not required.issubset(t.columns):raise ValueError(f'Manifest needs {sorted(required)}')
    t=t.sort_values(['split','subject','block'])
    arrays={}
    for split in ['development','test']:
        d=t[t.split==split]
        if d.empty:raise ValueError(f'No {split} observations')
        if not all(list(x)==list(range(1,9)) for _,x in d.groupby('subject')['block']):raise ValueError('Each participant needs blocks 1–8 in sequence')
        features=[np.load(f).ravel() for f in d.feature_file]
        if len({len(x) for x in features})!=1:raise ValueError('Feature dimension mismatch')
        arrays[split]=np.column_stack((np.stack(features),d.craving.to_numpy()))
    with h5py.File(a.output,'w') as f:
        f.create_dataset('data_in',data=arrays['development'].T,compression='gzip')
        f.create_dataset('data_out',data=arrays['test'].T,compression='gzip')
    print('Wrote',a.output)
if a.mat or a.manifest:
    x,y,xt,yt=load_mat(a.mat or a.output)
    print(dict(development_rows=len(y),holdout_rows=len(yt),voxels=x.shape[1],development_subjects=len(np.unique(groups(len(y)))),holdout_subjects=len(np.unique(groups(len(yt)))),craving_values=sorted(set(y)),cue_counts=np.bincount(cues(len(y))).tolist()))
else: p.error('Supply --mat to inspect or --manifest to assemble')
