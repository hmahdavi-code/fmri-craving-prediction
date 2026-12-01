"""Place coefficients into MNI mask and summarize atlas parcels (requires aligned mask and atlas)."""
import argparse
from pathlib import Path
import nibabel as nib,numpy as np,pandas as pd
p=argparse.ArgumentParser();p.add_argument('--weights',default='outputs/voxel_coefficients.csv');p.add_argument('--mask',required=True,help='NIfTI mask defining original MATLAB feature vector order');p.add_argument('--atlas',required=True,help='Brainnetome 246 atlas resampled to exactly the same mask grid');p.add_argument('--out',default='outputs');a=p.parse_args()
w=pd.read_csv(a.weights).mean_weight.to_numpy();mask=nib.load(a.mask);atlas=nib.load(a.atlas)
if mask.shape[:3]!=atlas.shape[:3] or not np.allclose(mask.affine,atlas.affine):raise ValueError('Mask and atlas must share voxel grid and affine; resample explicitly upstream')
m=mask.get_fdata()>0;A=atlas.get_fdata().astype(int)
if np.sum(m)!=len(w):raise ValueError('Mask voxel count differs from model feature count; require original feature-to-voxel mapping')
img=np.zeros(mask.shape[:3],dtype=np.float32);img[m]=w
out=Path(a.out);out.mkdir(parents=True,exist_ok=True);nib.save(nib.Nifti1Image(img,mask.affine,mask.header),out/'activity_signature.nii.gz')
rows=[]
for label in sorted(set(A[m])-{0}):
    ww=img[(A==label)&m];rows.append(dict(region_id=int(label),n_voxels=len(ww),mean_weight=float(ww.mean()),mean_absolute_weight=float(abs(ww).mean())))
pd.DataFrame(rows).to_csv(out/'brainnetome_summary.csv',index=False)
print('Saved signature and',len(rows),'atlas regions')
