import pandas as pd, numpy as np
pd.set_option('display.width',250)
new=pd.read_csv("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv")
new['label']=np.select([new.pos==1,new.neg==1],['pos','neg'],'ambiguous')
old=pd.read_csv("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/tcrdock/dt/01_05_2025_TCRvdb.csv")
j=new.merge(old[['name','log2FoldChange','padj']], left_on='tcr_id', right_on='name', how='left')
print("merged rows:", len(j), "unmatched:", int(j.name.isna().sum()))
for ep,direc in [('YLQPRTFLL','neg'),('GLCTLVAML','pos')]:
    d=j[(j.epitope_aa==ep)].copy()
    d['signed'] = -d.log2FoldChange if direc=='neg' else d.log2FoldChange
    pn=d[d.label!='ambiguous']
    val_corr = (pn.signed>0)&(pn.padj<1e-5)
    val_corr = val_corr.fillna(False)
    val_flip = ((pn.signed<0)&(pn.padj<1e-5)).fillna(False)
    print(f"\n{ep}: n(pos+neg)={len(pn)}  agreement correct-dir={((pn.label=='pos')==val_corr).mean():.4f}  flipped-dir={((pn.label=='pos')==val_flip).mean():.4f}")
    p=d[d.label=='pos']
    print(f"  pos rows={len(p)}, with lfc={int(p.log2FoldChange.notna().sum())}, signed>0 {int((p.signed>0).sum())}, signed<0 {int((p.signed<0).sum())}")
    print("  median raw lfc by label:", d.groupby('label').log2FoldChange.median().round(3).to_dict())
    print("  median padj by label:", {k:'%.3g'%v for k,v in d.groupby('label').padj.median().items()})
    print("  mean signed lfc by label:", d.groupby('label').signed.mean().round(3).to_dict())
    # padj sweep
    best=0
    for c in [0.05,0.01,1e-3,1e-4,1e-5,1e-6,1e-8,1e-10]:
        a=((pn.label=='pos')==(((pn.signed>0)&(pn.padj<c)).fillna(False))).mean()
        best=max(best,a)
    print("  best agreement over padj sweep: %.4f"%best)
# spot-check specific rows cited
for tid in ['1_4_H18_185_YLQPRTFLL','1_5_E3_50_YLQPRTFLL','2_16_F9_68_GLCTLVAML','2_15_F21_164_GLCTLVAML']:
    r=j[j.tcr_id==tid]
    if len(r): 
        rr=r.iloc[0]; sg = -rr.log2FoldChange if 'YLQ' in tid else rr.log2FoldChange
        print(f"{tid}: label={rr.label} signed_lfc={sg} padj={rr.padj}")
    else: print(tid,"NOT FOUND")
