import re
from pathlib import Path
import pandas as pd
SP = Path("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
CSV="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
CLON=['vj_aa','vj_v','vj_j','vdj_aa','vdj_v','vdj_j']
c=pd.read_parquet(SP/"atlas_cells.parquet", columns=CLON+['pathogen'])
for col in CLON+['pathogen']: c[col]=c[col].astype(str)
full=c[~(c[CLON]=='nan').any(axis=1)]
v=pd.read_csv(CSV)
A,B='cdr3_alpha_aa','cdr3_beta_aa'
print("unique (cdr3a,cdr3b) pairs in csv:", len(v[[A,B]].drop_duplicates()))
vp=set(map(tuple, v[[A,B]].dropna().drop_duplicates().values))
print("non-null unique pairs:", len(vp))
atl_all=set(map(tuple, full[['vj_aa','vdj_aa']].drop_duplicates().values))
print("exact pair overlap, FULL atlas:", len(atl_all&vp))
cov=full[full['pathogen']=='SARS-CoV-2']
print("exact pair overlap, TRUE covid cells:", len(set(map(tuple,cov[['vj_aa','vdj_aa']].drop_duplicates().values))&vp))
d=pd.read_parquet(SP/"atlas_clonotypes.parquet")
print("exact pair overlap, clonotype-table covid LABEL:", len(set(map(tuple,d.loc[d['pathogen']=='SARS-CoV-2',['vj_aa','vdj_aa']].drop_duplicates().values))&vp))
print("beta-only overlap:", len(set(full['vdj_aa'])&set(v[B].dropna())))

# DV convention in the VALIDATION csv IMGT / vdjdb gene columns
print("\n--- DV names in validation csv gene columns ---")
PRE=r'_(DV\d+)'; NEW=r'(?<=[0-9])(DV[0-9]+)'
for col in ['TRAV_vdjdb','TRAV_IMGT','TRBV_vdjdb','TRBV_IMGT']:
    u=sorted({x for x in v[col].dropna().astype(str) if 'DV' in x})
    if not u: print(f"{col}: no DV names"); continue
    print(f"{col}: {len(u)} DV names -> {u}")
    print("   precedent regex ->", sorted({re.sub(PRE,r'/\1',x) for x in u}))
    print("   lookbehind regex ->", sorted({re.sub(NEW,r'/\1',x) for x in u}))
