import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',500)
CSV="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
new = pd.read_csv(CSV)
new['label']=np.select([new.pos==1,new.neg==1],['pos','neg'],'ambiguous')
atl = pd.read_parquet(SP+"atlas_clonotypes.parquet")
print("parquet shape", atl.shape, list(atl.columns))
print("pathogen value_counts head:"); print(atl.pathogen.value_counts().head(15))
print("\npathogen values containing 'SARS':", [v for v in atl.pathogen.unique() if 'SARS' in str(v)])
print("n 'nan' strings per col:", {c:int((atl[c].astype(str)=='nan').sum()) for c in atl.columns})

atl['k']=atl.vj_aa.astype(str)+"|"+atl.vdj_aa.astype(str)
new['k']=new.cdr3_alpha_aa.astype(str)+"|"+new.cdr3_beta_aa.astype(str)
print("\nparquet unique k:", atl.k.nunique(), "rows:", len(atl), "dup rows:", len(atl)-atl.k.nunique())
# full clonotype def incl V/J
atl['kfull']=atl.k+"|"+atl.vj_v.astype(str)+"|"+atl.vj_j.astype(str)+"|"+atl.vdj_v.astype(str)+"|"+atl.vdj_j.astype(str)
print("parquet unique full clonotype (CDR3+VJ):", atl.kfull.nunique())

ov=set(atl.k)&set(new.k)
print("\n=== OVERLAP ===")
print("unique (cdr3a,cdr3b) overlap keys:", len(ov))
nov=new[new.k.isin(ov)]
print("new-file rows matching:", len(nov))
novd=nov.drop_duplicates(['k','epitope_aa'])
print("unique (key,epitope):", len(novd))
print("atlas parquet rows matching:", int(atl.k.isin(ov).sum()))
print("atlas unique full-clonotypes matching:", atl.loc[atl.k.isin(ov),'kfull'].nunique())
print("\ndeduped (key,epitope) x label:"); print(pd.crosstab(novd.epitope_aa,novd.label,margins=True))
print("\nraw rows x label:"); print(pd.crosstab(nov.epitope_aa,nov.label,margins=True))
use=novd[novd.label!='ambiguous']
print("\nusable pos+neg rows:", len(use), "pos",int((use.label=='pos').sum()),"neg",int((use.label=='neg').sum()),
      "posrate %.4f"%(use.label=='pos').mean())
print("DISTINCT clonotype KEYS in that usable set:", use.k.nunique())
print("full-file posrate among pos+neg: %.4f"%(new[new.label!='ambiguous'].label=='pos').mean(),
      " enrichment %.3f"%((use.label=='pos').mean()/(new[new.label!='ambiguous'].label=='pos').mean()))

# SARS subsets - several definitions, hunting for 56
sk=set(atl.loc[atl.pathogen=='SARS-CoV-2','k'])
print("\n=== SARS-CoV-2 pathogen subset ===")
print("unique SARS clonotype keys in atlas:", len(sk))
print("SARS full-clonotypes:", atl.loc[atl.pathogen=='SARS-CoV-2','kfull'].nunique())
print("overlap keys in SARS subset:", len(ov & sk))
print("atlas parquet rows (SARS) matching overlap:", int(((atl.pathogen=='SARS-CoV-2')&atl.k.isin(ov)).sum()))
print("atlas SARS full-clonotypes matching:", atl.loc[(atl.pathogen=='SARS-CoV-2')&atl.k.isin(ov),'kfull'].nunique())
novs=novd[novd.k.isin(sk)]
print("new (key,epitope) rows in SARS subset:", len(novs))
print(pd.crosstab(novs.epitope_aa,novs.label,margins=True))
print("new RAW rows in SARS subset:", int(new.k.isin(ov&sk).sum()))
# disease == COVID-19 variant
dk=set(atl.loc[atl.disease.astype(str).str.contains('COVID',na=False),'k'])
print("overlap keys with atlas disease~COVID:", len(ov&dk))
