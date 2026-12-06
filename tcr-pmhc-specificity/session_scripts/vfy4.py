import pandas as pd, numpy as np
pd.set_option('display.width',250)
CSV="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
new=pd.read_csv(CSV); new['label']=np.select([new.pos==1,new.neg==1],['pos','neg'],'ambiguous')
atl=pd.read_parquet(SP+"atlas_clonotypes.parquet")
betas=set(atl.vdj_aa.astype(str))
raw=new[new.cdr3_beta_aa.astype(str).isin(betas)].copy()
print("=== beta-only dedup sensitivity (SARS epitopes YLQ+TTD) ===")
for name, rule in [("first (agent's)", lambda d: d.drop_duplicates(['cdr3_beta_aa','epitope_aa'])),
                   ("last",          lambda d: d.drop_duplicates(['cdr3_beta_aa','epitope_aa'],keep='last'))]:
    nb=rule(raw); u=nb[nb.label!='ambiguous']
    s=u[u.epitope_aa.isin(['YLQPRTFLL','TTDPSFLGRY'])]
    print(f"{name}: all n={len(u)} pos={(u.label=='pos').sum()} neg={(u.label=='neg').sum()} | SARS n={len(s)} pos={(s.label=='pos').sum()} neg={(s.label=='neg').sum()}")
# drop conflicting groups
cg=raw.groupby(['cdr3_beta_aa','epitope_aa']).label.nunique()
conf=set(cg[cg>1].index)
nb=raw.drop_duplicates(['cdr3_beta_aa','epitope_aa'])
keep=nb[~nb.set_index(['cdr3_beta_aa','epitope_aa']).index.isin(conf)]
u=keep[keep.label!='ambiguous']; s=u[u.epitope_aa.isin(['YLQPRTFLL','TTDPSFLGRY'])]
print(f"drop-conflicting: all n={len(u)} pos={(u.label=='pos').sum()} neg={(u.label=='neg').sum()} | SARS n={len(s)} pos={(s.label=='pos').sum()} neg={(s.label=='neg').sum()}")
print("conflicting (beta,epitope) groups overall:", len(conf))
sconf=[k for k in conf if k[1] in ('YLQPRTFLL','TTDPSFLGRY')]
print("conflicting groups among SARS epitopes:", len(sconf), "of", int(nb.epitope_aa.isin(['YLQPRTFLL','TTDPSFLGRY']).sum()))

print("\n=== OLD FILE ===")
OLD="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/tcrdock/dt/01_05_2025_TCRvdb.csv"
old=pd.read_csv(OLD)
print("shape", old.shape, "| n epitopes", old.epitope_aa.nunique())
print("has cols:", [c for c in old.columns if any(s in c.lower() for s in ['log2','padj','valid','name'])])
print("non-null log2FoldChange:", int(old.log2FoldChange.notna().sum()))
print("epitopes with lfc:", old[old.log2FoldChange.notna()].epitope_aa.value_counts().to_dict())
print("new tcr_id subset of old name:", set(new.tcr_id).issubset(set(old.name)), "| n new ids in old:", int(new.tcr_id.isin(set(old.name)).sum()))
old['key']=old.cdr3_alpha_aa.astype(str)+"|"+old.cdr3_beta_aa.astype(str)+"|"+old.epitope_aa.astype(str)
new['key']=new.cdr3_alpha_aa.astype(str)+"|"+new.cdr3_beta_aa.astype(str)+"|"+new.epitope_aa.astype(str)
print("new unique keys:", new.key.nunique(), "old unique keys:", old.key.nunique())
print("new rows matching an old key:", int(new.key.isin(set(old.key)).sum()))
j=new.merge(old[['key','log2FoldChange','padj','validates']].drop_duplicates('key'), on='key', how='left')
for ep,direc in [('YLQPRTFLL','neg'),('GLCTLVAML','pos')]:
    d=j[(j.epitope_aa==ep)&(j.label!='ambiguous')].copy()
    sgn = -d.log2FoldChange if direc=='neg' else d.log2FoldChange
    a_corr=((d.label=='pos')==((sgn>0)&(d.padj<1e-5))).mean()
    a_wrong=((d.label=='pos')==(((-sgn)>0)&(d.padj<1e-5))).mean()
    print(f"\n{ep} n={len(d)} agreement(correct dir)={a_corr:.4f} agreement(flipped dir)={a_wrong:.4f}")
    p=j[(j.epitope_aa==ep)&(j.label=='pos')]
    lf=p.log2FoldChange.dropna()
    print(f"  pos rows={len(p)} with lfc={len(lf)}; sign: >0 {(lf>0).sum()} <0 {(lf<0).sum()}")
    print("  median lfc by label:", j[j.epitope_aa==ep].groupby('label').log2FoldChange.median().round(3).to_dict())
    print("  median padj by label:", j[j.epitope_aa==ep].groupby('label').padj.median().to_dict())
    if 'validates' in old.columns:
        dd=j[(j.epitope_aa==ep)&(j.label!='ambiguous')]
        print("  agreement(new pos == old validates):", ((dd.label=='pos')==(dd.validates==True)).mean().round(4))
# GIL/NLV/TTD validates all False?
for ep in ['GILGFVFTL','NLVPMVATV','TTDPSFLGRY']:
    dd=j[j.epitope_aa==ep]
    print(f"{ep}: old validates value_counts {dd.validates.value_counts(dropna=False).to_dict()}, non-null lfc {int(dd.log2FoldChange.notna().sum())}")
