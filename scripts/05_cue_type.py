"""Drug (1) versus neutral (0) task blocks using PCA100 + linear regression."""
import argparse,sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from journal_pipeline import *
p=argparse.ArgumentParser();p.add_argument('--mat',required=True);p.add_argument('--out',default='outputs');p.add_argument('--folds',type=int,default=5);a=p.parse_args()
X,_,xt,_=load_mat(a.mat);y=cues(len(X));yt=cues(len(xt));g=groups(len(X));est=model('pca',LinearRegression(),100)
scores=oof(X,y,g,est,a.folds);results=[dict(split='development',**classification_metrics(y,scores,0.5,1))]
pd.DataFrame({'subject':g,'cue_type':y,'score':scores}).to_csv(Path(a.out)/'cue_oof_predictions.csv',index=False)
est.fit(X,y);held=est.predict(xt);results.append(dict(split='heldout',**classification_metrics(yt,held,0.5,1)))
save_metrics(results,Path(a.out)/'cue_metrics.csv');pd.DataFrame({'subject':groups(len(yt)),'cue_type':yt,'score':held}).to_csv(Path(a.out)/'cue_heldout_predictions.csv',index=False)
print(pd.DataFrame(results).to_string(index=False))
