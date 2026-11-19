import numpy as np
from craving_fmri.core import make_pipeline,stratified_error,voxel_weights
from craving_fmri.analysis import grouped_cv,binary_cv,permutation_test,model_comparison
from craving_fmri.atlas import aggregate_atlas

def sample():
    rng=np.random.default_rng(0)
    groups=np.repeat(np.arange(10),8)
    X=rng.normal(size=(80,12))+np.repeat(rng.normal(size=(10,12)),8,axis=0)*0.2
    y=np.tile([1,2,3,4,1,2,3,4],10).astype(float)
    return X,y,groups

def test_regression_and_weights():
    X,y,g=sample();pipe=make_pipeline(n_features=4,variance_threshold=0)
    pred,metrics=grouped_cv(X,y,g,pipe,5)
    assert len(pred)==80 and np.isfinite(metrics['stratified_rmse'])
    pipe.fit(X,y);w=voxel_weights(pipe,X.shape[1]);assert w.shape==(12,)
    assert len(aggregate_atlas(w,np.tile([1,2,3],4)))==3

def test_binary_and_permutation():
    X,y,g=sample()
    result=binary_cv(X,y,g,n_components=4)
    assert 0<=result['accuracy']<=1
    obs,null,p=permutation_test(X,y,g,make_pipeline(n_features=4,variance_threshold=0),2,n_splits=5)
    assert len(null)==2 and 0<p<=1

def test_compare():
    X,y,g=sample()
    out=model_comparison(X,y,g,n_splits=5,feature_counts=(4,),models=('linear',),methods=('pca','anova'))
    assert len(out)==10
