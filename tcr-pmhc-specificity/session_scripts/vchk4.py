import pandas as pd
SP='/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/'
v = pd.read_csv('/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv')
print("validation rows", len(v), "cols", len(v.columns))
print(v['epitope_aa'].value_counts().to_dict())
print(v['hla_long'].value_counts().to_dict())
print(v.groupby(['epitope_aa','hla_long']).size().to_dict())
print("label sums pos/neg/amb:", {c:int(v[c].sum()) for c in ['pos','neg','ambiguous'] if c in v.columns})

c = pd.read_parquet(SP+'atlas_clonotypes.parquet')
print("\nclonotype parquet rows", len(c), "cols", list(c.columns))
print("pathogen value_counts head:", c['pathogen'].value_counts().head(6).to_dict())
cov = c[c['pathogen']=='SARS-CoV-2']
print("SARS-CoV-2 clonotype rows:", len(cov))
key=['vj_aa','vj_v','vj_j','vdj_aa','vdj_v','vdj_j']
print("unique full clonotypes overall:", len(c.drop_duplicates(key)))
print("unique full clonotypes in covid:", len(cov.drop_duplicates(key)))
print("unique (cdr3a,cdr3b) overall:", len(c.drop_duplicates(['vj_aa','vdj_aa'])))
print("unique (cdr3a,cdr3b) covid:", len(cov.drop_duplicates(['vj_aa','vdj_aa'])))
# 'nan' strings present?
for col in key+['pathogen','disease']:
    n=(c[col].astype(str)=='nan').sum()
    print(f"  '{col}' literal-nan rows: {n}")
