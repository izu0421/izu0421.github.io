import csv
from pathlib import Path
import pandas as pd
SP = Path("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
TD = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock")
jg=set(); vg=set()
with open(TD/"tcrdock/tcrdist/db/combo_xcr_w_mouse_and_human.tsv") as f:
    for r in csv.DictReader(f,delimiter='\t'):
        if r['organism']=='human' and r['chain'] in ('A','B') and r['region']=='J': jg.add(r['id'])
with open(TD/"tcrdock/db/new_human_vg_alignments_v1.tsv") as f:
    for r in csv.DictReader(f,delimiter='\t'): vg.add(r['v_gene'])
VALID={'vj_v':vg,'vdj_v':vg,'vj_j':jg,'vdj_j':jg}
def resolve(g,v):
    if g in v: return g,False
    fb=g.split('*')[0]+"*01"
    return (fb,True) if fb in v else (None,None)
CLON=['vj_aa','vj_v','vj_j','vdj_aa','vdj_v','vdj_j']
NEW=r'(?<=[0-9])(DV[0-9]+)'

c=pd.read_parquet(SP/"atlas_cells.parquet", columns=CLON+['pathogen'])
for col in CLON+['pathogen']: c[col]=c[col].astype(str)
full=c[~(c[CLON]=='nan').any(axis=1)]
cov=full[full['pathogen']=='SARS-CoV-2'].drop_duplicates(CLON).reset_index(drop=True)
print("TRUE covid clonotypes:",len(cov))
for mode in ['raw','fixed']:
    d=cov.copy()
    if mode=='fixed':
        for col in ['vj_v','vdj_v']: d[col]=d[col].str.replace(NEW,r'/\1',regex=True)
    ok=pd.Series(True,index=d.index)
    for col in ['vj_v','vj_j','vdj_v','vdj_j']:
        m={n:resolve(n,VALID[col])[0] for n in set(d[col])}
        bad=d[col].map(lambda x,m=m:m[x] is None)
        ok&=~bad
        if bad.sum(): print(f"  [{mode}] fail {col}: {int(bad.sum())}", d.loc[bad,col].value_counts().to_dict())
    print(f"{mode}: pass {int(ok.sum())}/{len(d)} = {ok.mean()*100:.4f}%  fail {int((~ok).sum())}")

# idempotency of regex on ALL 8 slash names, + exactness
cl=pd.read_parquet(SP/"atlas_clonotypes.parquet")
sl=sorted(g for g in set(cl['vj_v']) if '/DV' in g)
print("\nall slash names:",len(sl))
s=pd.Series(sl).str.replace(NEW,r'/\1',regex=True)
print("idempotent on all:", bool((s.values==pd.Series(sl).values).all()))
for n in sl:
    g,fb=resolve(n,vg); print(f"  {n} -> {g}  fallback={fb}  clonotypes={int((cl['vj_v']==n).sum())}")
