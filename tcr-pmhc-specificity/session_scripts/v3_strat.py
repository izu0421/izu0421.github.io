import pandas as pd, numpy as np
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
tcr=["vj_aa","vj_v","vj_j","vdj_aa","vdj_v","vdj_j"]
cov=pd.read_parquet(SP+"v2_covid.parquet")
print("covid paired cells",len(cov))
cov["cid"]=cov[tcr].agg("|".join,axis=1)
g=cov.groupby("cid")
n=g.size()
print("\n=== EXPANSION (cells per COVID clonotype) ===")
print("clonotypes",len(n),"mean %.3f"%n.mean(),"median",n.median(),"max",n.max())
for t in [1,2,3,5,10,20,50,100,200,500]:
    print(f"  =={t} singletons" if t==1 else f"  >={t}:", (n==1).sum() if t==1 else (n>=t).sum())
print("cells covered by >=10-cell clonotypes:", n[n>=10].sum())
nd=g.donor_id.nunique()
print("public (>=2 donors):",(nd>=2).sum()," >=3 donors:",(nd>=3).sum())
big=n.idxmax(); print("largest clone",n.max(),"max cells in one donor:",cov[cov.cid==big].donor_id.value_counts().iloc[0])
# CD8
cd8=set(cov.loc[cov.annotation_level_1=="T CD8","cid"])
print("\n=== CD8 ===")
print("CD8 covid paired cells:",(cov.annotation_level_1=="T CD8").sum())
print("unique CD8 clonotypes (>=1 CD8 cell):",len(cd8))
iscd8=n.index.isin(list(cd8))
for t in [2,3,5,10,20,50]:
    print(f"  CD8 & >={t} cells:", ((n>=t)&iscd8).sum())
print("\n=== RECOMMENDATION FILTERS ===")
sel=(n>=5)&(nd>=2)&iscd8
print("CD8 & >=5 cells & >=2 donors:", sel.sum(), " clone size range", n[sel].min(),"-",n[sel].max(), " max donors", nd[sel].max())
print("CD8 & >=50 cells:", ((n>=50)&iscd8).sum())
print("CD8 & >=20 cells:", ((n>=20)&iscd8).sum())
# motif at clonotype level
print("\n=== MOTIF ===")
mo=g.motif.agg(["nunique",lambda s:(s!="nan").any(),lambda s:(s=="nan").any()])
mo.columns=["nuniq","any_assigned","any_nan"]
mo2=cov[cov.motif!="nan"].groupby("cid").motif.nunique()
print("max distinct non-nan motifs per clonotype:",mo2.max()," clonotypes with >1:",(mo2>1).sum())
print("clonotypes with >=1 motif:",len(mo2))
mixed=((mo.any_assigned)&(mo.any_nan)).sum()
print("clonotypes MIXED assigned/nan:",mixed)
print("fully unassigned:",len(n)-len(mo2))
cm=cov[cov.motif!="nan"].groupby("cid").motif.first()
cs=cm.value_counts()
print("distinct motif ids:",len(cs),"mean clonotypes/cluster %.3f"%cs.mean(),"median",cs.median(),"max",cs.max())
print("singleton clusters:",(cs==1).sum(), "%.2f%%"%(100*(cs==1).mean()))
for t in [2,3,5,10,20,50,100]:
    print(f"  clusters >={t}:",(cs>=t).sum()," covering clonotypes:",cs[cs>=t].sum())
print("top25 sizes:",list(cs.head(25).values))
# random pool
val=pd.read_csv("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv")
vk=set(val.cdr3_alpha_aa.astype(str)+"|"+val.cdr3_beta_aa.astype(str))
k2=cov.drop_duplicates("cid").set_index("cid")[["vj_aa","vdj_aa"]]
k2["k2"]=k2.vj_aa+"|"+k2.vdj_aa
inval=k2.k2.isin(vk)
sing_mot=cm.map(cs).eq(1).reindex(n.index)
pool=(n==1)&iscd8&sing_mot.fillna(False).values&(~inval.reindex(n.index).fillna(False).values)
print("\nrandom pool (CD8 & singleton clone & singleton motif cluster & not in validation):",pool.sum())
# strategy (a) in covid: exact-match
print("\n=== STRATEGY (a) in COVID cells ===")
mm=k2[inval]
print("unique validated pairs present in COVID cells:",mm.k2.nunique()," V/J-resolved clonotypes:",len(mm))
ids=set(mm.index)
sub=n[n.index.isin(ids)]
print("cells total:",sub.sum()," mean %.2f"%sub.mean()," max",sub.max()," with >=10 cells:",(sub>=10).sum())
print("of these clonotypes, CD8:",len(ids & cd8))
print("overlap of validated-COVID clonotypes with CD8&>=20-cell pool:", len(ids & set(n.index[(n>=20)&iscd8])))
print("overlap with the 682 (CD8&>=5&>=2donor):", len(ids & set(n.index[sel])))
