import pandas as pd, numpy as np
pd.set_option('display.width', 240); pd.set_option('display.max_rows', 400)
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
j = pd.read_pickle(SP+"joined_old_new.pkl")
old = pd.read_pickle(SP+"old_df.pkl")
print("old rows with non-null log2FoldChange, per epitope (top):")
print(old[old.log2FoldChange.notna()].epitope_aa.value_counts().head(10))
print("old total non-null lfc:", old.log2FoldChange.notna().sum(), "of", len(old))

for ep,direction in [('YLQPRTFLL','neg'),('GLCTLVAML','pos')]:
    s = j[(j.epitope_aa==ep)].copy()
    s['signed_lfc'] = -s.log2FoldChange if direction=='neg' else s.log2FoldChange
    print(f"\n########## {ep} (direction={direction}) ##########")
    print("lfc non-null:", s.log2FoldChange.notna().sum(), "/", len(s))
    print("signed_lfc summary by new label:")
    print(s.groupby(s[['pos','neg','ambiguous']].idxmax(axis=1))['signed_lfc'].describe())
    print("padj summary by new label (log10):")
    print(s.groupby(s[['pos','neg','ambiguous']].idxmax(axis=1))['padj'].apply(lambda x: np.log10(x.replace(0,1e-300)).describe()))
    # padj sweep
    print("\npadj cutoff sweep: accuracy of (signed_lfc>0 & padj<cut) vs new pos, ambiguous excluded")
    nz = s[s.ambiguous==0]
    for cut in [0.05,0.01,1e-3,1e-4,1e-5,1e-6,1e-8,1e-10]:
        pred = (nz.signed_lfc>0)&(nz.padj<cut)
        print(f"  cut={cut:g}: acc={(pred==nz.pos.astype(bool)).mean():.4f}  FP={int((pred&(nz.pos==0)).sum())} FN={int((~pred&(nz.pos==1)).sum())}")
    # discordant detail
    nz5 = nz.copy(); nz5['pred'] = (nz5.signed_lfc>0)&(nz5.padj<1e-5)
    d = nz5[nz5.pred!=nz5.pos.astype(bool)]
    print(f"\n{len(d)} discordant rows at padj<1e-5:")
    print(d[['tcr_id','pos','neg','signed_lfc','log2FoldChange','padj','baseMean']].sort_values('padj').to_string(index=False))
