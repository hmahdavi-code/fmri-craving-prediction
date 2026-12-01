"""Descriptive cue distribution, t-SNE, and extreme heldout participant slopes."""
import argparse,sys
from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from journal_pipeline import *
p=argparse.ArgumentParser();p.add_argument('--mat',required=True);p.add_argument('--out',default='outputs');p.add_argument('--tsne',action='store_true');a=p.parse_args();X,y,xt,yt=load_mat(a.mat);root=Path(a.out);root.mkdir(exist_ok=True,parents=True)
co=cues(len(y));cc=pd.crosstab(pd.Series(co,name='cue'),pd.Series(y,name='craving'));cc.to_csv(root/'craving_distribution.csv');cc.T.plot(kind='bar');plt.xlabel('Craving rating');plt.ylabel('Observations');plt.tight_layout();plt.savefig(root/'craving_distribution.png',dpi=180);plt.close()
f=root/'regression_heldout_predictions.csv'
if f.exists():
    d=pd.read_csv(f);plt.figure();
    for sid,grp in d.groupby('subject'):
        low=grp.iloc[np.argmin(grp.craving)];high=grp.iloc[np.argmax(grp.craving)];plt.plot([low.craving,high.craving],[low.prediction,high.prediction],marker='o',alpha=.7)
    plt.xlabel('Observed craving');plt.ylabel('Predicted craving');plt.tight_layout();plt.savefig(root/'heldout_extreme_pairs.png',dpi=180);plt.close()
if a.tsne:
    from sklearn.manifold import TSNE
    from sklearn.decomposition import PCA
    # Unsupervised visualization only, not used to train the models.
    Z=PCA(n_components=min(50,len(y)-1),svd_solver='randomized',random_state=42).fit_transform(X)
    emb=TSNE(n_components=2,random_state=42,perplexity=min(30,max(2,(len(y)-1)//3))).fit_transform(Z)
    plt.figure()
    for level in np.unique(y):plt.scatter(emb[y==level,0],emb[y==level,1],s=12,label=str(level))
    plt.legend(title='Craving');plt.tight_layout();plt.savefig(root/'tsne_craving.png',dpi=180);plt.close()
print('Supplementary plots in',root)
