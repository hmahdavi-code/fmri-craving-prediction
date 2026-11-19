"""Leakage-aware estimators and metrics. Reconstructed, not original published code."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_regression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

class FeatureSelector(BaseEstimator, TransformerMixin):
    """Feature selection fitted ONLY on training data within a Pipeline."""
    def __init__(self, method='pca', n_features=100):
        self.method=method
        self.n_features=n_features
    def fit(self, X, y=None):
        if self.method=='pca':
            self.estimator_=PCA(n_components=min(self.n_features, X.shape[0], X.shape[1]), svd_solver='full')
        elif self.method=='anova':
            self.estimator_=SelectKBest(score_func=f_regression,k=min(self.n_features,X.shape[1]))
        else: raise ValueError('method must be pca or anova')
        self.estimator_.fit(X,y)
        return self
    def transform(self,X): return self.estimator_.transform(X)

def make_pipeline(method='pca',n_features=100,model='linear',random_state=42,variance_threshold=0.001):
    models={
      'linear':LinearRegression(),
      'ridge':Ridge(alpha=1.0),
      'lasso':Lasso(alpha=0.1,max_iter=10000),
      'elasticnet':ElasticNet(alpha=0.1,l1_ratio=0.5,max_iter=10000),
      'random_forest':RandomForestRegressor(n_estimators=100,random_state=random_state,n_jobs=1),
    }
    if model=='xgboost':
        try: from xgboost import XGBRegressor
        except ImportError as e: raise ImportError('pip install xgboost') from e
        estimator=XGBRegressor(n_estimators=100,random_state=random_state,n_jobs=1)
    else: estimator=models[model]
    return Pipeline([
      ('variance',VarianceThreshold(threshold=variance_threshold)),
      ('center',StandardScaler(with_mean=True,with_std=False)),
      ('selector',FeatureSelector(method,n_features)),
      ('reg',estimator),
    ])

def stratified_error(y_true,y_pred,kind='rmse'):
    y_true=np.asarray(y_true);y_pred=np.asarray(y_pred)
    errors=[]
    for level in np.unique(y_true):
        mask=y_true==level
        if kind=='rmse':errors.append(np.sqrt(mean_squared_error(y_true[mask],y_pred[mask])))
        elif kind=='mae':errors.append(mean_absolute_error(y_true[mask],y_pred[mask]))
        else:raise ValueError('kind must be rmse or mae')
    return float(np.mean(errors))

def voxel_weights(pipeline,n_input_features):
    """Back-project PCA+linear coefficients; zero out variance-filtered features."""
    if pipeline.named_steps['selector'].method!='pca' or not hasattr(pipeline.named_steps['reg'],'coef_'):
        raise ValueError('PCA and linear coefficients required')
    sel=pipeline.named_steps['selector'].estimator_
    w=sel.components_.T @ np.ravel(pipeline.named_steps['reg'].coef_)
    out=np.zeros(n_input_features)
    out[pipeline.named_steps['variance'].get_support()]=w
    return out
