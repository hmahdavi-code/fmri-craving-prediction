"""Research reconstruction: grouped nested model selection, null testing, and classification."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_val_predict
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from .core import make_pipeline, stratified_error

def regression_metrics(y,pred):
    return {'stratified_rmse':stratified_error(y,pred,'rmse'),
            'stratified_mae':stratified_error(y,pred,'mae'),
            'pearson_r':float(pearsonr(y,pred).statistic) if np.std(y)>0 and np.std(pred)>0 else float('nan')}

def grouped_cv(X,y,groups,estimator,n_splits=5):
    cv=GroupKFold(n_splits=n_splits)
    pred=cross_val_predict(estimator,X,y,groups=groups,cv=cv)
    return pred,regression_metrics(y,pred)

def model_comparison(X,y,groups,n_splits=5,feature_counts=(50,100),models=('linear','ridge','lasso','elasticnet','random_forest','xgboost'),methods=('pca','anova')):
    """Nested GroupKFold: tuning is performed only on each outer training fold."""
    outer=GroupKFold(n_splits=n_splits)
    rows=[]
    for method in methods:
      for model in models:
        for fold,(tr,te) in enumerate(outer.split(X,y,groups),1):
          inner_groups=np.unique(groups[tr])
          inner=GroupKFold(n_splits=min(4,len(inner_groups)))
          pipe=make_pipeline(method,feature_counts[0],model)
          grid=GridSearchCV(pipe,{'selector__n_features':list(feature_counts)},
             cv=inner.split(X[tr],y[tr],groups[tr]),scoring='neg_mean_squared_error',n_jobs=1,error_score='raise')
          grid.fit(X[tr],y[tr])
          pred=grid.predict(X[te])
          rows.append({'method':method,'model':model,'fold':fold,'n_train':len(tr),'n_test':len(te),
                       'best_features':grid.best_params_['selector__n_features'],**regression_metrics(y[te],pred)})
    return pd.DataFrame(rows)

def permutation_test(X,y,groups,estimator,n_permutations=100,seed=42,n_splits=5):
    """Permute entire 8-block craving sequences between participants, preserving within-subject patterns.
    Requires equal block counts and a consistent block order within subjects. Interpretation depends
    on whether subjects are exchangeable; this is NOT the original paper's exact permutation procedure.
    """
    unique,counts=np.unique(groups,return_counts=True)
    if len(set(counts))!=1:raise ValueError('Subject-level permutation requires equal block counts')
    idx=[np.flatnonzero(groups==s) for s in unique]
    rng=np.random.default_rng(seed)
    _,observed=grouped_cv(X,y,groups,estimator,n_splits)
    null=[]
    for i in range(n_permutations):
      perm=rng.permutation(len(idx))
      yp=y.copy()
      for target,source in enumerate(perm):yp[idx[target]]=y[idx[source]]
      _,m=grouped_cv(X,yp,groups,clone(estimator),n_splits)
      null.append({'permutation':i+1,**m})
    null=pd.DataFrame(null)
    p=(1+np.sum(null['stratified_rmse']<=observed['stratified_rmse']))/(1+len(null))
    return observed,null,float(p)

def binary_cv(X,y,groups,n_components=50,task='high_low',n_splits=5):
    """Fixed threshold avoids choosing it from held-out labels."""
    y=np.asarray(y)
    if task=='high_low':
        keep=np.isin(y,[1,4]);X,y,groups=X[keep],y[keep],groups[keep]
        truth=(y==4).astype(int); threshold=2.5
    elif task=='cue':
        truth=y.astype(int);threshold=0.5
    else:raise ValueError('task must be high_low or cue')
    estimator=make_pipeline('pca',n_components,'linear')
    pred=cross_val_predict(estimator,X,y,groups=groups,cv=GroupKFold(n_splits=n_splits))
    labels=(pred>threshold).astype(int)
    return {'n_samples':len(y),'accuracy':float(accuracy_score(truth,labels)),
            'f1':float(f1_score(truth,labels,zero_division=0)),
            'auc_roc':float(roc_auc_score(truth,pred)) if len(np.unique(truth))==2 else float('nan')}
