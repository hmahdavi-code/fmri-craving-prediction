"""Command line demo for reconstructed workflows."""
import argparse
import json
from pathlib import Path
import pandas as pd
from .data import load_table
from .core import make_pipeline,voxel_weights
from .analysis import grouped_cv,model_comparison,permutation_test,binary_cv

def main():
    ap=argparse.ArgumentParser(description='Research reconstruction, not exact paper replication')
    ap.add_argument('--data',required=True,help='CSV with subject_id, craving, cue_type, voxel_*')
    ap.add_argument('--output',default='results')
    ap.add_argument('--task',choices=['regression','compare','permutation','high_low','cue','weights'],default='regression')
    ap.add_argument('--permutations',type=int,default=100)
    ap.add_argument('--folds',type=int,default=5)
    ap.add_argument('--components',type=int,default=100)
    ap.add_argument('--quick',action='store_true',help='Limit model comparison for smoke testing')
    args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    df,X,y,groups=load_table(args.data)
    model=make_pipeline(n_features=args.components)
    if args.task=='regression':
        pred,metrics=grouped_cv(X,y,groups,model,args.folds)
        df.assign(predicted_craving=pred).to_csv(out/'predictions.csv',index=False)
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    elif args.task=='compare':
        kw={'models':('linear','ridge'),'methods':('pca',),'feature_counts':(min(args.components,10),)} if args.quick else {}
        model_comparison(X,y,groups,args.folds,**kw).to_csv(out/'model_comparison.csv',index=False)
    elif args.task=='permutation':
        observed,null,p=permutation_test(X,y,groups,model,args.permutations,n_splits=args.folds)
        null.to_csv(out/'permutation_null.csv',index=False)
        (out/'permutation_result.json').write_text(json.dumps({'observed':observed,'p_value':p},indent=2))
    elif args.task in ('high_low','cue'):
        target=y if args.task=='high_low' else df['cue_type'].to_numpy()
        result=binary_cv(X,target,groups,n_components=args.components if args.task=='cue' else min(50,args.components),task=args.task,n_splits=args.folds)
        (out/'classification_metrics.json').write_text(json.dumps(result,indent=2))
    elif args.task=='weights':
        model.fit(X,y)
        pd.DataFrame({'feature':[c for c in df if c.startswith('voxel_')],
          'weight':voxel_weights(model,X.shape[1])}).to_csv(out/'voxel_weights.csv',index=False)
    print('Saved results in',out)
if __name__=='__main__':main()
