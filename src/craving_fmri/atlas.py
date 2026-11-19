"""Summarize back-projected voxel weights using a matching parcellation vector."""
import numpy as np
import pandas as pd

def aggregate_atlas(weights,labels):
    weights=np.asarray(weights);labels=np.asarray(labels)
    if len(weights)!=len(labels):raise ValueError('Atlas labels must match voxel ordering and length')
    return pd.DataFrame([{'region_id':int(r),'n_voxels':int(np.sum(labels==r)),
      'mean_weight':float(np.mean(weights[labels==r]))} for r in np.unique(labels) if r>0])
