"""Publication-style ROC, null distributions, region weights, and exploratory t-SNE."""
import argparse
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,roc_auc_score
p=argparse.ArgumentParser();p.add_argument('--out',default='outputs');a=p.parse_args();root=Path(a.out)
for nm,positive,col in [('extreme',4,'actual_craving'),('cue',1,'cue_type')]:
    f=root/f'{nm}_heldout_predictions.csv'
    if f.exists():
        df=pd.read_csv(f);y=(df[col]==positive).to_numpy();score=df.score.to_numpy()
        if len(np.unique(y))==2:
            fpr,tpr,_=roc_curve(y,score);plt.figure();plt.plot(fpr,tpr,label=f'AUC={roc_auc_score(y,score):.3f}');plt.plot([0,1],[0,1],'--');plt.xlabel('False positive rate');plt.ylabel('True positive rate');plt.legend();plt.tight_layout();plt.savefig(root/f'{nm}_heldout_roc.png',dpi=180);plt.close()
for task in ('regression','extreme','cue'):
    f=root/f'permutation_{task}.csv'
    if f.exists():
        df=pd.read_csv(f);plt.figure();plt.hist(df.loc[df.kind=='permuted','score'],bins=30);plt.axvline(df.loc[df.kind=='observed','score'].iloc[0],label='Observed',color='black');plt.legend();plt.xlabel('Evaluation statistic');plt.ylabel('Frequency');plt.tight_layout();plt.savefig(root/f'{task}_permutation.png',dpi=180);plt.close()
f=root/'brainnetome_summary.csv'
if f.exists():
    d=pd.read_csv(f);plt.figure(figsize=(13,4));plt.bar(d.region_id,d.mean_weight);plt.xlabel('Brainnetome region ID');plt.ylabel('Mean model weight');plt.tight_layout();plt.savefig(root/'brainnetome_weights.png',dpi=180);plt.close()
print('Saved available figures in',root)
