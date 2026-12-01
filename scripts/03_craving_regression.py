"""PCA100 + linear regression; subject-level five-fold development and heldout evaluation."""
import argparse,sys
from pathlib import Path
import pandas as pd,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from journal_pipeline import *
p=argparse.ArgumentParser();p.add_argument('--mat',required=True);p.add_argument('--out',default='outputs');p.add_argument('--folds',type=int,default=5);a=p.parse_args()
X,y,xt,yt=load_mat(a.mat);g=groups(len(y));est=model('pca',LinearRegression(),100)
yp=oof(X,y,g,est,a.folds);print('Development',reg_metrics(y,yp));save_metrics([dict(split='development',**reg_metrics(y,yp))],Path(a.out)/'regression_metrics.csv')
pd.DataFrame({'subject':g,'craving':y,'prediction':yp}).to_csv(Path(a.out)/'regression_oof_predictions.csv',index=False)
est.fit(X,y);pred=est.predict(xt);m=reg_metrics(yt,pred);print('Heldout',m)
save_metrics([dict(split='development',**reg_metrics(y,yp)),dict(split='heldout',**m)],Path(a.out)/'regression_metrics.csv')
pd.DataFrame({'subject':groups(len(yt)),'craving':yt,'prediction':pred}).to_csv(Path(a.out)/'regression_heldout_predictions.csv',index=False)
