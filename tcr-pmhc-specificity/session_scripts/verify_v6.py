from pathlib import Path
import pandas as pd
SP = Path("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
CSV="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
CLON=['vj_aa','vj_v','vj_j','vdj_aa','vdj_v','vdj_j']
c=pd.read_parquet(SP/"atlas_cells.parquet", columns=CLON+['pathogen'])
for col in CLON+['pathogen']: c[col]=c[col].astype(str)
print("ALL cells pathogen==SARS-CoV-2 (no chain filter):", int((c['pathogen']=='SARS-CoV-2').sum()))
full=c[~(c[CLON]=='nan').any(axis=1)]

v=pd.read_csv(CSV)
print("\ncsv rows:",len(v))
print("cols:",list(v.columns))
cand=[x for x in v.columns if 'cdr3' in x.lower()]
print("cdr3 cols:",cand)
print("unique cdr3a+cdr3b:", len(v.drop_duplicates(['cdr3a','cdr3b'])) if {'cdr3a','cdr3b'}<=set(v.columns) else 'n/a')
for col in ['pos','neg','ambiguous','epitope_aa','hla_long','data_origin']:
    if col in v.columns: print(col, dict(v[col].value_counts(dropna=False)))

if {'cdr3a','cdr3b'}<=set(v.columns):
    vp=set(map(tuple, v[['cdr3a','cdr3b']].dropna().drop_duplicates().values))
    atl_all=set(map(tuple, full[['vj_aa','vdj_aa']].drop_duplicates().values))
    print("\nexact (cdr3a,cdr3b) overlap, all atlas:", len(atl_all & vp))
    covc=full[full['pathogen']=='SARS-CoV-2']
    atl_cov=set(map(tuple, covc[['vj_aa','vdj_aa']].drop_duplicates().values))
    print("overlap within TRUE covid cell subset:", len(atl_cov & vp))
    d=pd.read_parquet(SP/"atlas_clonotypes.parquet")
    atl_covlbl=set(map(tuple, d.loc[d['pathogen']=='SARS-CoV-2',['vj_aa','vdj_aa']].drop_duplicates().values))
    print("overlap within clonotype-table covid LABEL:", len(atl_covlbl & vp))
    print("beta-only overlap:", len(set(full['vdj_aa']) & set(v['cdr3b'].dropna())))
