import pandas as pd, numpy as np
pd.set_option('display.width', 240); pd.set_option('display.max_rows', 400)
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
new = pd.read_pickle(SP+"new_df.pkl")
atl = pd.read_parquet(SP+"atlas_clonotypes.parquet")
print("atlas clonotypes:", atl.shape, list(atl.columns))
print(atl.pathogen.value_counts().head(8))

new['label'] = np.select([new.pos==1,new.neg==1],['pos','neg'],'ambiguous')
# pure signed-lfc threshold check (quick)
atl['k'] = atl.vj_aa.astype(str)+"|"+atl.vdj_aa.astype(str)
new['k'] = new.cdr3_alpha_aa.astype(str)+"|"+new.cdr3_beta_aa.astype(str)

ov_keys = set(atl.k) & set(new.k)
print("\n### STEP 3: exact paired-CDR3 overlap ###")
print("overlapping (cdr3a,cdr3b) keys:", len(ov_keys))
nov = new[new.k.isin(ov_keys)].copy()
print("new-file rows matching:", len(nov))
print("atlas clonotype rows matching:", int(atl.k.isin(ov_keys).sum()))

print("\n-- per epitope x label for the overlap (new-file rows) --")
ct = pd.crosstab(nov.epitope_aa, nov.label, margins=True)
print(ct)
print("\n-- per epitope x label, deduplicated to unique (cdr3a,cdr3b,epitope) --")
novd = nov.drop_duplicates(['k','epitope_aa'])
print(pd.crosstab(novd.epitope_aa, novd.label, margins=True))
print("\n-- unique overlapping keys per epitope (a key can map to >1 epitope) --")
print(nov.groupby('epitope_aa').k.nunique())
multi = nov.groupby('k').epitope_aa.nunique()
print("overlap keys mapping to >1 epitope:", int((multi>1).sum()))

print("\n-- usable labelled validation set (pos+neg only) --")
use = novd[novd.label.isin(['pos','neg'])]
print("n =", len(use), " pos =", int((use.label=='pos').sum()), " neg =", int((use.label=='neg').sum()))
print("positive rate = %.3f" % (use.label=='pos').mean())
print(pd.crosstab(use.epitope_aa, use.label, margins=True))

# SARS-CoV-2 only (pathogen column in atlas) and epitope-level SARS subset
sars_keys = set(atl.loc[atl.pathogen=='SARS-CoV-2','k'])
print("\n-- restricted to atlas pathogen=='SARS-CoV-2' clonotypes --")
novs = novd[novd.k.isin(sars_keys)]
print("rows:", len(novs))
print(pd.crosstab(novs.epitope_aa, novs.label, margins=True))
use_s = novs[novs.label.isin(['pos','neg'])]
print("usable pos+neg:", len(use_s), "pos", int((use_s.label=='pos').sum()), "neg", int((use_s.label=='neg').sum()))

# SARS-CoV-2 EPITOPES only (YLQ + TTD per table.tsv)
print("\n-- new-file rows whose EPITOPE is SARS-CoV-2 (YLQPRTFLL, TTDPSFLGRY) within overlap --")
sars_ep = novd[novd.epitope_aa.isin(['YLQPRTFLL','TTDPSFLGRY'])]
print(pd.crosstab(sars_ep.epitope_aa, sars_ep.label, margins=True))

# what pathogen/disease do the overlapping atlas clonotypes carry?
aov = atl[atl.k.isin(ov_keys)]
print("\n-- atlas pathogen annotation of overlapping clonotypes --")
print(aov.pathogen.value_counts())
print("\n-- atlas disease annotation (top 10) --")
print(aov.disease.value_counts().head(10))

# cross-table: atlas pathogen vs new-file epitope for the overlap
mg = nov.merge(atl[['k','pathogen','disease']].drop_duplicates(), on='k', how='left')
print("\n-- atlas pathogen x new epitope (overlap, cross-joined) --")
print(pd.crosstab(mg.epitope_aa, mg.pathogen))

# beta-only overlap for reference
bov = set(atl.vdj_aa.astype(str)) & set(new.cdr3_beta_aa.astype(str))
print("\nbeta-only matches:", len(bov))
nb = new[new.cdr3_beta_aa.isin(bov)].drop_duplicates(['cdr3_beta_aa','epitope_aa'])
print(pd.crosstab(nb.epitope_aa, nb.label, margins=True))

use.to_csv(SP+"overlap_labelled.csv", index=False)
