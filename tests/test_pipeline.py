import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from journal_pipeline import groups,cues,group_stratified_rmse,model,choose_threshold,weight_map,null_permute_trajectories

def test_group_and_cue_alignment():
    assert groups(24).tolist()==[0]*8+[1]*8+[2]*8
    assert cues(16).tolist()==[0,1]*8

def test_preserve_trajectories():
    y=np.arange(32);g=groups(len(y));z=null_permute_trajectories(y,g,np.random.default_rng(0))
    assert set(map(tuple,z.reshape(-1,8)))==set(map(tuple,y.reshape(-1,8)))

def test_weight_inverse_variance_mask():
    rng=np.random.default_rng(1);x=rng.normal(size=(48,12));x[:,3]=0
    y=rng.integers(1,5,size=48)
    est=model('pca',n_components=5);est.fit(x,y);w=weight_map(est,12)
    assert w.shape==(12,) and w[3]==0

def test_threshold_not_using_heldout():
    cut=choose_threshold(np.array([1,1,4,4]),np.array([1,2,3,4]))
    assert 2<=cut<=3

def test_stratified_rmse():
    y=np.array([1,1,4,4]); pred=np.array([2,2,3,3]); assert group_stratified_rmse(y,pred)==1
