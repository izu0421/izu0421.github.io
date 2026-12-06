import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',500)
CSV="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
new=pd.read_csv(CSV); new['label']=np.select([new.pos==1,new.neg==1],['pos','neg'],'ambiguous')
atl=pd.read_parquet(SP+"atlas_clonotypes.parquet")
atl['k']=atl.vj_aa.astype(str)+"|"+atl.vdj_aa.astype(str)
new['k']=new.cdr3_alpha_aa.astype(str)+"|"+new.cdr3_beta_aa.astype(str)
ov=set(atl.k)&set(new.k)
aov=atl[atl.k.isin(ov)].copy()
print("=== why 120 rows for 108 keys? ===")
g=aov.groupby('k')
print("keys with >1 row:", int((g.size()>1).sum()))
multi=aov[aov.k.isin(g.size()[g.size()>1].index)].sort_values('k')
# does the duplication come from V/J differing, or pathogen/disease differing?
nvj = multi.groupby('k').apply(lambda d: d[['vj_v','vj_j','vdj_v','vdj_j']].drop_duplicates().shape[0], include_groups=False)
npd = multi.groupby('k').apply(lambda d: d[['pathogen','disease']].drop_duplicates().shape[0], include_groups=False)
print("dup keys where V/J genes differ:", int((nvj>1).sum()), " where pathogen/disease differ:", int((npd>1).sum()))
print(multi[['k','vj_v','vj_j','vdj_v','vdj_j','pathogen','disease']].to_string(index=False))
print("\n=== atlas pathogen / disease annotation of the 120 matching rows ===")
print(aov.pathogen.value_counts().to_dict())
print(aov.disease.value_counts().head(12).to_dict())
print("\n=== V/J completeness of the 120 ===")
bad = aov[['vj_v','vj_j','vdj_v','vdj_j']].astype(str).isin(['nan','None','','NA']).any(axis=1)
print("rows with any missing V/J:", int(bad.sum()), "of", len(aov))
print("\n=== BETA-ONLY route ===")
betas=set(atl.vdj_aa.astype(str))
nb=new.drop_duplicates(['cdr3_beta_aa','epitope_aa'])
nb=nb[nb.cdr3_beta_aa.astype(str).isin(betas)]
print("(beta,epitope) rows:", len(nb), " unique beta:", nb.cdr3_beta_aa.nunique())
print("unique beta in new file matching atlas (no epitope dedup):", new.loc[new.cdr3_beta_aa.astype(str).isin(betas),'cdr3_beta_aa'].nunique())
print(pd.crosstab(nb.epitope_aa,nb.label,margins=True))
u=nb[nb.label!='ambiguous']
print("usable n=%d pos=%d neg=%d posrate=%.4f"%(len(u),(u.label=='pos').sum(),(u.label=='neg').sum(),(u.label=='pos').mean()))
s=u[u.epitope_aa.isin(['YLQPRTFLL','TTDPSFLGRY'])]
print("SARS epitopes only: n=%d pos=%d neg=%d posrate=%.4f"%(len(s),(s.label=='pos').sum(),(s.label=='neg').sum(),(s.label=='pos').mean()))
# how many conflicting labels lost by (beta,epitope) dedup?
raw=new[new.cdr3_beta_aa.astype(str).isin(betas)]
cg=raw.groupby(['cdr3_beta_aa','epitope_aa']).label.nunique()
print("beta+epitope groups in beta-overlap with conflicting labels:", int((cg>1).sum()), "of", len(cg))
print("raw new rows matching beta-only:", len(raw))
