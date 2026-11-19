"""Generate completely synthetic demonstration data; not patient records."""
from pathlib import Path
import numpy as np
import pandas as pd
rng=np.random.default_rng(42)
rows=[]
for subject in range(20):
  baseline=rng.normal(size=16)
  for block in range(8):
    cue=block%2
    voxel=baseline+rng.normal(size=16)*0.8+cue*np.r_[0.6,0.3,np.zeros(14)]
    craving=int(np.clip(np.rint(2.2+0.4*voxel[0]+0.5*cue+rng.normal(scale=0.8)),1,4))
    rows.append({'subject_id':subject,'block':block,'cue_type':cue,'craving':craving,
      **{f'voxel_{i}':float(v) for i,v in enumerate(voxel)}})
out=Path('examples/synthetic_blocks.csv');pd.DataFrame(rows).to_csv(out,index=False)
print('Wrote',out)
