"""Create illustrative axial slices and normalized weight maps from a spatial coefficient map."""
import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument('--signature',required=True,help='Aligned coefficient NIfTI from step 08')
p.add_argument('--reference',help='Optional anatomically aligned 3D T1 reference image')
p.add_argument('--out',default='outputs')
p.add_argument('--scale',type=float,default=1.,help='Optional positive scalar applied to coefficient magnitudes for display')
p.add_argument('--slices',type=int,default=18)
a=p.parse_args()
if a.scale<=0: p.error('--scale must be positive')
img=nib.load(a.signature)
weights=np.asarray(img.get_fdata(),dtype=float)*a.scale
if weights.ndim!=3: raise ValueError('Signature must be a 3D NIfTI')
if a.reference:
    ref=nib.load(a.reference)
    if ref.shape!=img.shape or not np.allclose(ref.affine,img.affine):
        raise ValueError('Reference must be on the same affine and voxel grid as the signature')
    reference=ref.get_fdata()
else: reference=None
root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
scaled=nib.Nifti1Image(weights.astype(np.float32),img.affine,img.header)
nib.save(scaled,root/'activity_signature_display.nii.gz')
z=np.flatnonzero(np.any(np.abs(weights)>0,axis=(0,1)))
if not len(z): raise ValueError('No nonzero coefficients to plot')
zs=np.unique(np.linspace(int(z[0]),int(z[-1]), min(a.slices,len(z)),dtype=int))
ncol=6;nrow=int(np.ceil(len(zs)/ncol))
fig,axs=plt.subplots(nrow,ncol,figsize=(15,2.7*nrow),squeeze=False)
lim=np.nanpercentile(abs(weights[weights!=0]),99)
for ax in axs.ravel(): ax.axis('off')
for ax,zval in zip(axs.ravel(),zs):
    if reference is not None:ax.imshow(np.rot90(reference[:,:,zval]),cmap='gray',interpolation='nearest')
    plane=np.rot90(weights[:,:,zval])
    im=ax.imshow(np.ma.masked_where(plane==0,plane),cmap='coolwarm',vmin=-lim,vmax=lim,interpolation='nearest',alpha=.8)
    ax.set_title(f'Slice {zval}',fontsize=10)
fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.65,label='Model coefficient (display scale)')
fig.savefig(root/'activity_signature_slices.png',dpi=160,bbox_inches='tight')
plt.close(fig)
print('Saved display NIfTI and slices')
