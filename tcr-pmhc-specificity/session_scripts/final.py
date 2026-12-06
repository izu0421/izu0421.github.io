import pandas as pd, numpy as np
pd.set_option('display.width', 240)
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
new = pd.read_pickle(SP+"new_df.pkl"); atl = pd.read_parquet(SP+"atlas_clonotypes.parquet")
new['label'] = np.select([new.pos==1,new.neg==1],['pos','neg'],'ambiguous')
atl['k'] = atl.vj_aa.astype(str)+"|"+atl.vdj_aa.astype(str)
new['k'] = new.cdr3_alpha_aa.astype(str)+"|"+new.cdr3_beta_aa.astype(str)
ov = set(atl.k)&set(new.k)
print("overlap keys:", len(ov))
sk = set(atl.loc[atl.pathogen=='SARS-CoV-2','k'])
print("overlap keys also in atlas SARS-CoV-2 subset:", len(ov & sk))
print("overlap keys NOT in SARS subset:", len(ov - sk))
print("\nBASE RATES in full file: pos+neg=%d, pos=%.3f" % ((new.label!='ambiguous').sum(), (new[new.label!='ambiguous'].label=='pos').mean()))
nov = new[new.k.isin(ov)].drop_duplicates(['k','epitope_aa'])
print("overlap pos rate (pos+neg) = %.3f  (enrichment %.2fx)" % (
 (nov[nov.label!='ambiguous'].label=='pos').mean(),
 (nov[nov.label!='ambiguous'].label=='pos').mean()/(new[new.label!='ambiguous'].label=='pos').mean()))
multi = nov.groupby('k').epitope_aa.nunique()
print("\nmulti-epitope overlap key(s):")
print(nov[nov.k.isin(multi[multi>1].index)][['tcr_id','cdr3_alpha_aa','cdr3_beta_aa','epitope_aa','label']].to_string(index=False))

print("\n### BETA-ONLY route ###")
nb = new.drop_duplicates(['cdr3_beta_aa','epitope_aa'])
nb = nb[nb.cdr3_beta_aa.isin(set(atl.vdj_aa.astype(str)))]
print("rows:", len(nb), " unique beta:", nb.cdr3_beta_aa.nunique())
print(pd.crosstab(nb.epitope_aa, nb.label, margins=True))
u = nb[nb.label!='ambiguous']
print("usable pos+neg = %d (pos %d / neg %d, pos rate %.3f)" % (len(u),(u.label=='pos').sum(),(u.label=='neg').sum(),(u.label=='pos').mean()))
s = u[u.epitope_aa.isin(['YLQPRTFLL','TTDPSFLGRY'])]
print("SARS-CoV-2 epitopes only: n=%d pos=%d neg=%d (pos rate %.3f)" % (len(s),(s.label=='pos').sum(),(s.label=='neg').sum(),(s.label=='pos').mean()))

print("\n### V/J completeness of overlapping atlas clonotypes (needed for TCRdock) ###")
aov = atl[atl.k.isin(ov)]
ok = ~aov[['vj_v','vj_j','vdj_v','vdj_j']].isin(['nan','None','']).any(axis=1) & aov[['vj_v','vj_j','vdj_v','vdj_j']].notna().all(axis=1)
print("atlas rows in overlap:", len(aov), " with all 4 V/J genes:", int(ok.sum()))
print("\n### how many NEW SARS-CoV-2 atlas clonotypes are candidates to predict (not in validation file) ###")
sars = atl[atl.pathogen=='SARS-CoV-2'].drop_duplicates('k')
print("unique SARS-CoV-2 clonotypes:", len(sars), " of which already in val file:", int(sars.k.isin(set(new.k)).sum()))
