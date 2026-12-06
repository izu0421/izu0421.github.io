import pandas as pd, numpy as np
pd.set_option('display.width', 240); pd.set_option('display.max_rows', 400)
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/"
new = pd.read_pickle(SP+"new_df.pkl")
old = pd.read_csv("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/tcrdock/dt/01_05_2025_TCRvdb.csv")
print("OLD shape", old.shape); print("old cols", list(old.columns))
print("\nold epitope counts:\n", old.epitope_aa.value_counts())
print("\nold has lfc cols:", [c for c in old.columns if 'log2' in c or 'padj' in c])
print("\nnew has lfc cols:", [c for c in new.columns if 'log2' in c.lower() or 'padj' in c.lower() or 'base' in c.lower()])

PADJ=1e-5
old['validates_YLQconv'] = False
m = old.epitope_aa=='YLQPRTFLL'
old.loc[m,'validates_YLQconv'] = ((old.log2FoldChange<0)&(old.padj<PADJ)).fillna(False)[m]
m = old.epitope_aa=='GLCTLVAML'
old.loc[m,'validates_YLQconv'] = ((old.log2FoldChange>0)&(old.padj<PADJ)).fillna(False)[m]
# also compute the naive "lfc>0 everywhere" alternative
old['valid_lfc_pos'] = ((old.log2FoldChange>0)&(old.padj<PADJ)).fillna(False)
old['valid_lfc_neg'] = ((old.log2FoldChange<0)&(old.padj<PADJ)).fillna(False)

key=['cdr3_alpha_aa','cdr3_beta_aa','epitope_aa']
oldk = old.drop_duplicates(key)
newk = new.drop_duplicates(key)
print("\nold unique keys", len(oldk), " new unique keys", len(newk))
j = newk.merge(oldk, on=key, how='inner', suffixes=('_new','_old'))
print("JOINED rows on cdr3a+cdr3b+epitope:", len(j))
print("joined per epitope:\n", j.epitope_aa.value_counts())

for ep in sorted(j.epitope_aa.unique()):
    s = j[j.epitope_aa==ep]
    print(f"\n===== {ep}  (n={len(s)}) =====")
    print("new label counts: pos=%d neg=%d amb=%d" % (s.pos.sum(), s.neg.sum(), s.ambiguous.sum()))
    nz = s[s.ambiguous==0]
    print("-- pos vs old 'validates' using OLD per-epitope direction convention:")
    print(pd.crosstab(nz.pos, nz.validates_YLQconv))
    print("-- pos vs (lfc>0 & padj<1e-5):")
    print(pd.crosstab(nz.pos, nz.valid_lfc_pos))
    print("-- pos vs (lfc<0 & padj<1e-5):")
    print(pd.crosstab(nz.pos, nz.valid_lfc_neg))
    print("-- pos vs sign(lfc) ignoring padj:")
    print(pd.crosstab(nz.pos, np.sign(nz.log2FoldChange)))
    print("-- mean log2FoldChange by new label: pos=%.3f neg=%.3f amb=%.3f" % (
        s.loc[s.pos==1,'log2FoldChange'].mean(), s.loc[s.neg==1,'log2FoldChange'].mean(),
        s.loc[s.ambiguous==1,'log2FoldChange'].mean()))
    print("-- median log2FoldChange by new label: pos=%.3f neg=%.3f amb=%.3f" % (
        s.loc[s.pos==1,'log2FoldChange'].median(), s.loc[s.neg==1,'log2FoldChange'].median(),
        s.loc[s.ambiguous==1,'log2FoldChange'].median()))
    print("-- median padj by new label: pos=%.3g neg=%.3g amb=%.3g" % (
        s.loc[s.pos==1,'padj'].median(), s.loc[s.neg==1,'padj'].median(),
        s.loc[s.ambiguous==1,'padj'].median()))
    # agreement rates
    for name,col in [('old_direction_conv','validates_YLQconv'),('lfc>0','valid_lfc_pos'),('lfc<0','valid_lfc_neg')]:
        agree = (nz.pos.astype(bool)==nz[col]).mean()
        print(f"   agreement(new pos == {name}) = {agree:.3f}")

# overall
nz = j[j.ambiguous==0]
print("\n===== ALL JOINED (ambiguous excluded, n=%d) =====" % len(nz))
for name,col in [('old_direction_conv','validates_YLQconv'),('lfc>0','valid_lfc_pos'),('lfc<0','valid_lfc_neg')]:
    print(f"agreement(new pos == {name}) = {(nz.pos.astype(bool)==nz[col]).mean():.3f}")
# tcr_id match?
print("\nold 'name' vs new 'tcr_id' example:", old['name'].iloc[0], "|", new['tcr_id'].iloc[0])
print("overlap of id strings:", len(set(old['name']) & set(new['tcr_id'])), "of old", old['name'].nunique(), "new", new['tcr_id'].nunique())
j.to_pickle(SP+"joined_old_new.pkl")
old.to_pickle(SP+"old_df.pkl")
