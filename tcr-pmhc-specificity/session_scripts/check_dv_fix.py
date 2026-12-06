import csv, re
from pathlib import Path
import pandas as pd

TCRDOCK_DIR = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock")
SP = Path("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/"
          "-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/"
          "0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")

v_genes, j_genes = set(), set()
with open(TCRDOCK_DIR/"tcrdock"/"tcrdist"/"db"/"combo_xcr_w_mouse_and_human.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        if row['organism']=='human' and row['chain'] in ('A','B') and row['region']=='J':
            j_genes.add(row['id'])
with open(TCRDOCK_DIR/"tcrdock"/"db"/"new_human_vg_alignments_v1.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        v_genes.add(row['v_gene'])

def resolve(gene, valid):
    if gene in valid: return gene, False
    fb = gene.split('*')[0] + "*01"
    if fb in valid: return fb, True
    return None, None

print("all db V genes containing DV:", sorted(g for g in v_genes if 'DV' in g))
print()
print("db has TRBV12-2 family?", sorted(g for g in v_genes if g.startswith('TRBV12-2')))
print("db has TRBV17 family? ", sorted(g for g in v_genes if g.startswith('TRBV17')))
print("db has TRBV7-5 family?", sorted(g for g in v_genes if g.startswith('TRBV7-5')))
print("db has TRDV/TRDJ?     ", sorted(g for g in v_genes|j_genes if g.startswith(('TRDV','TRDJ'))))
print()

bad = ['TRAV14DV4*01','TRAV23DV6*01','TRAV29DV5*01','TRAV36DV7*01','TRAV38-2DV8*01']
PRECEDENT = lambda s: re.sub(r'_(DV\d+)', r'/\1', s)
FIX       = lambda s: re.sub(r'(?<=[0-9])(DV[0-9]+)', r'/\1', s)
print("=== regex comparison on the 5 unresolvable TRAV names ===")
for g in bad:
    p, fx = PRECEDENT(g), FIX(g)
    print(f"  {g:18s} precedent->{p:18s} resolves={resolve(p,v_genes)[0] is not None}"
          f"   fixed->{fx:18s} resolves={resolve(fx,v_genes)[0] is not None}")
print()
# does FIX break the already-good '/DV' names?
good = ['TRAV14/DV4*01','TRAV23/DV6*01','TRAV29/DV5*01','TRAV29/DV5*04','TRAV36/DV7*01','TRAV38-2/DV8*01']
print("=== FIX idempotency on names already using '/DV' ===")
for g in good:
    print(f"  {g:18s} -> {FIX(g):18s} unchanged={FIX(g)==g}")
print()

df = pd.read_parquet(SP/"atlas_clonotypes.parquet").rename(
    columns={'vj_v':'va','vj_j':'ja','vdj_v':'vb','vdj_j':'jb'})
n = len(df)
cov = df['pathogen'].astype(str)=='SARS-CoV-2'

def passfrac(apply_fix):
    ok = pd.Series(True, index=df.index)
    for col, valid in [('va',v_genes),('ja',j_genes),('vb',v_genes),('jb',j_genes)]:
        s = df[col].astype(str)
        if apply_fix and col in ('va','vb'):
            s = s.str.replace(r'(?<=[0-9])(DV[0-9]+)', r'/\1', regex=True)
        m = {x: resolve(x, valid)[0] is not None for x in set(s)}
        ok &= s.map(m)
    return ok

for label, fix in [("RAW (no regex)", False), ("WITH DV regex fix", True)]:
    ok = passfrac(fix)
    print(f"=== {label} ===")
    print(f"  all clonotypes:  {ok.sum():>9d}/{n} = {ok.mean()*100:.4f}%   fail={(~ok).sum()}")
    okc = ok[cov]
    print(f"  SARS-CoV-2:      {okc.sum():>9d}/{cov.sum()} = {okc.mean()*100:.4f}%   fail={(~okc).sum()}")

# how many raw-atlas clonotypes carry each DV spelling
s = df['va'].astype(str)
print()
print("clonotypes with bare-concat DV spelling (no slash):", s.str.contains(r'[0-9]DV[0-9]').sum())
print("clonotypes with '/DV' spelling:                    ", s.str.contains('/DV').sum())
print()
print("per-name clonotype counts for the 5 bare-concat names:")
print(s[s.isin(bad)].value_counts().to_string())
print()
print("per-name clonotype counts for unresolvable vb/jb:")
print(df['vb'].astype(str).value_counts().reindex(['TRBV12-2*01','TRBV17*01','TRBV7-5*01','TRDV1*01']).to_string())
print(df['jb'].astype(str).value_counts().reindex(['TRDJ1*01']).to_string())
print()
print("SARS-CoV-2 breakdown of the 8 failures:")
sub = df[cov]
print(sub['vb'].astype(str).value_counts().reindex(['TRBV12-2*01','TRBV17*01','TRBV7-5*01','TRDV1*01']).to_string())
