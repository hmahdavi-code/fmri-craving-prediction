"""Input: a subject-level table, one row per fMRI task block. No raw MRI data bundled."""
import numpy as np
import pandas as pd

def load_table(path):
    df=pd.read_csv(path)
    required={'subject_id','craving','cue_type'}
    if not required.issubset(df):raise ValueError(f'Missing columns: {sorted(required-set(df))}')
    features=[c for c in df if c.startswith('voxel_')]
    if not features:raise ValueError('Expected voxel_0, voxel_1, ... feature columns')
    if df[['subject_id','craving','cue_type']+features].isnull().any().any():raise ValueError('Missing values in required columns')
    if not set(df['cue_type'].unique()).issubset({0,1}):raise ValueError('cue_type must be 0 or 1')
    if not set(df['craving'].unique()).issubset({1,2,3,4}):raise ValueError('craving must be 1-4')
    return df,df[features].to_numpy(dtype=float),df['craving'].to_numpy(dtype=float),df['subject_id'].to_numpy()
