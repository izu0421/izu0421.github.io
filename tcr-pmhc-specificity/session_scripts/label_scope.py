import pandas as pd, numpy as np
pd.set_option('display.width', 220); pd.set_option('display.max_rows', 300)

NEW = "/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
OLD = "/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/tcrdock/dt/01_05_2025_TCRvdb.csv"

df = pd.read_csv(NEW)
print("### STEP 1 ###")
print("shape", df.shape)
print("columns", list(df.columns))
print("\ndtypes:\n", df[['pos','neg','ambiguous']].dtypes)
for c in ['pos','neg','ambiguous']:
    print(c, "unique:", sorted(df[c].dropna().unique()), "nulls:", df[c].isna().sum())
print("\nmarginal sums:\n", df[['pos','neg','ambiguous']].sum())
print("\nrowsum value counts:\n", df[['pos','neg','ambiguous']].sum(axis=1).value_counts().sort_index())
print("\nFULL CROSSTAB of (pos,neg,ambiguous) combinations:")
combo = df.groupby(['pos','neg','ambiguous']).size().rename('n').reset_index()
print(combo.to_string(index=False))
print("\nall-zero rows:", int(((df.pos==0)&(df.neg==0)&(df.ambiguous==0)).sum()))
print("\npairwise crosstab pos x neg:\n", pd.crosstab(df.pos, df.neg))
print("\npairwise crosstab pos x ambiguous:\n", pd.crosstab(df.pos, df.ambiguous))
print("\npairwise crosstab neg x ambiguous:\n", pd.crosstab(df.neg, df.ambiguous))

print("\n### per-epitope combination counts ###")
t = df.groupby(['epitope_aa','pos','neg','ambiguous']).size().rename('n').reset_index()
print(t.to_string(index=False))
print("\nper-epitope marginals:")
m = df.groupby('epitope_aa')[['pos','neg','ambiguous']].sum()
m['n_rows'] = df.groupby('epitope_aa').size()
m['pos_frac_of_pos_neg'] = m['pos']/(m['pos']+m['neg'])
print(m)
print("\nhla_long x epitope:\n", pd.crosstab(df.epitope_aa, df.hla_long))
print("\nduplicate (cdr3a,cdr3b) pairs:", int(df.duplicated(['cdr3_alpha_aa','cdr3_beta_aa']).sum()))
print("duplicate (cdr3a,cdr3b,epitope):", int(df.duplicated(['cdr3_alpha_aa','cdr3_beta_aa','epitope_aa']).sum()))
# are the dup pairs across epitopes with conflicting labels?
dups = df[df.duplicated(['cdr3_alpha_aa','cdr3_beta_aa'], keep=False)]
print("\nrows in duplicated cdr3 pairs:", len(dups))
if len(dups):
    print(dups[['tcr_id','cdr3_alpha_aa','cdr3_beta_aa','epitope_aa','pos','neg','ambiguous']].sort_values(['cdr3_alpha_aa','cdr3_beta_aa']).to_string(index=False))
df.to_pickle("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/new_df.pkl")
