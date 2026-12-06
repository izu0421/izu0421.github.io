import h5py, numpy as np, pandas as pd
H="/home/yzy21/rfs/rfs-teichlab-nfs-iCNyzSAaucw/lmd76/code_hpc/data/tcellatlas.h5ad"
f=h5py.File(H,'r')
obs=f['obs']
print("OBS KEYS:", list(obs.keys()))
for k in list(obs.keys()):
    o=obs[k]
    if isinstance(o,h5py.Group):
        print(k,"GROUP", list(o.keys()), "ncat=", o['categories'].shape if 'categories' in o else None)
    else:
        print(k,"DSET", o.shape, o.dtype)
