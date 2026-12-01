"""Compare PCA/ANOVA feature selection and all seven regression model families."""
import argparse,sys,json
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.model_selection import GroupKFold,GridSearchCV
from sklearn.metrics import make_scorer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from journal_pipeline import *
p=argparse.ArgumentParser();p.add_argument('--mat',required=True);p.add_argument('--methods',nargs='+',choices=['pca','anova'],default=['pca','anova']);p.add_argument('--folds',type=int,default=5);p.add_argument('--out',default='outputs/model_comparison.csv');p.add_argument('--jobs',type=int,default=1);a=p.parse_args()
X,y,_,_=load_mat(a.mat);g=groups(len(y));rows=[]
for method in a.methods:
    for grid in candidates(method):
        name=type(grid['reg'][0]).__name__;base=model(method,n_components=50)
        # GridSearchCV scores folds only; preprocessing is inside the estimator pipeline.
        search=GridSearchCV(base,grid,scoring=make_scorer(group_stratified_rmse,greater_is_better=False),cv=GroupKFold(a.folds),n_jobs=a.jobs,error_score='raise',refit=True)
        print('Searching',method,name,flush=True)
        search.fit(X,y,groups=g)
        rows.append(dict(feature_selection=method,model=name,cv_stratified_rmse=-search.best_score_,fold_sd=float(search.cv_results_['std_test_score'][search.best_index_]),best_parameters=json.dumps({k:str(v) for k,v in search.best_params_.items()})))
        save_metrics(rows,a.out)
print(pd.DataFrame(rows).sort_values('cv_stratified_rmse').to_string(index=False))
