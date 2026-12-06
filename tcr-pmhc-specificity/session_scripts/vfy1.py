import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_rows',500)
CSV="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
new = pd.read_csv(CSV)
print("shape", new.shape)
print("dtypes", new[['pos','neg','ambiguous']].dtypes.to_dict())
print("nulls", new[['pos','neg','ambiguous']].isna().sum().to_dict())
print("valsets", {c:sorted(new[c].unique().tolist()) for c in ['pos','neg','ambiguous']})
print("rowsum vc", new[['pos','neg','ambiguous']].sum(axis=1).value_counts().to_dict())
print("marginals", new[['pos','neg','ambiguous']].sum().to_dict())
print("combo crosstab:")
print(new.groupby(['pos','neg','ambiguous']).size())
new['label']=np.select([new.pos==1,new.neg==1],['pos','neg'],'ambiguous')
print("\nepitope x label:"); print(pd.crosstab(new.epitope_aa,new.label,margins=True))
print("\nepitope counts:", new.epitope_aa.value_counts().to_dict())
print("hla x epitope:"); print(pd.crosstab(new.epitope_aa,new.hla_long))
print("data_origin:", new.data_origin.value_counts().to_dict())
print("\ncols matching log2/padj/base/pvalue/stat/lfcSE:",
      [c for c in new.columns if any(s in c.lower() for s in ['log2','padj','base','pvalue','lfcse','stat'])])
# duplicates
d2=new.duplicated(['cdr3_alpha_aa','cdr3_beta_aa'],keep=False)
d3=new.duplicated(['cdr3_alpha_aa','cdr3_beta_aa','epitope_aa'],keep=False)
print("\nunique (a,b) pairs:", new.drop_duplicates(['cdr3_alpha_aa','cdr3_beta_aa']).shape[0])
print("rows in dup (a,b) groups:", int(d2.sum()), " n dup groups:", new[d2].groupby(['cdr3_alpha_aa','cdr3_beta_aa']).ngroups)
print("rows in dup (a,b,ep) groups:", int(d3.sum()), " n dup groups:", new[d3].groupby(['cdr3_alpha_aa','cdr3_beta_aa','epitope_aa']).ngroups)
print(new[d2][['tcr_id','cdr3_alpha_aa','cdr3_beta_aa','epitope_aa','label']].sort_values(['cdr3_alpha_aa','cdr3_beta_aa']).to_string(index=False))
g=new[d3].groupby(['cdr3_alpha_aa','cdr3_beta_aa','epitope_aa']).label.nunique()
print("same-epitope dup groups with CONFLICTING labels:", int((g>1).sum()))
