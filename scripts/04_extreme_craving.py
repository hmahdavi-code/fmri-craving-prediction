"""Low/high craving (1 versus 4); maintain participant identity before filtering."""
import argparse,sys
from pathlib import Path
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from journal_pipeline import *
p=argparse.ArgumentParser();p.add_argument('--mat',required=True);p.add_argument('--out',default='outputs');p.add_argument('--folds',type=int,default=5);a=p.parse_args()
X,y,xt,yt=load_mat(a.mat);g=groups(len(y));gh=groups(len(yt));m=np.isin(y,[1,4]);mh=np.isin(yt,[1,4]);X,y,g=X[m],y[m],g[m];xt,yt,gh=xt[mh],yt[mh],gh[mh]
if len(np.unique(y))<2:raise ValueError('Both craving states 1 and 4 required')
est=model('pca',LinearRegression(),50)
# Threshold uses development out-of-fold scores only.
scores=oof(X,y,g,est,a.folds);cut=choose_threshold(y,scores,4)
results=[dict(split='development',threshold=cut,**classification_metrics(y,scores,cut,4))]
pd.DataFrame({'subject':g,'actual_craving':y,'score':scores,'predicted_high':(scores>cut).astype(int)}).to_csv(Path(a.out)/'extreme_oof_predictions.csv',index=False)
est.fit(X,y);held=est.predict(xt);results.append(dict(split='heldout',threshold=cut,**classification_metrics(yt,held,cut,4)))
save_metrics(results,Path(a.out)/'extreme_metrics.csv')
pd.DataFrame({'subject':gh,'actual_craving':yt,'score':held,'predicted_high':(held>cut).astype(int)}).to_csv(Path(a.out)/'extreme_heldout_predictions.csv',index=False)
print(pd.DataFrame(results).to_string(index=False))
