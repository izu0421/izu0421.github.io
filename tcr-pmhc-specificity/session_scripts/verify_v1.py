import csv, re
from pathlib import Path
import pandas as pd

SP = Path("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
TD = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock")

# --- germline dbs ---
jg=set()
with open(TD/"tcrdock/tcrdist/db/combo_xcr_w_mouse_and_human.tsv") as f:
    for r in csv.DictReader(f, delimiter='\t'):
        if r['organism']=='human' and r['chain'] in ('A','B') and r['region']=='J':
            jg.add(r['id'])
vg=set()
with open(TD/"tcrdock/db/new_human_vg_alignments_v1.tsv") as f:
    for r in csv.DictReader(f, delimiter='\t'):
        vg.add(r['v_gene'])
print("V db ids:", len(vg), " J db ids:", len(jg))
print("DV inventory:", sorted(g for g in vg if 'DV' in g))
print("TRBV12-2 fam in db:", sorted(g for g in vg if g.startswith('TRBV12-2')))
print("TRBV17 fam in db:", sorted(g for g in vg if g.startswith('TRBV17')))
print("TRBV7-5 fam in db:", sorted(g for g in vg if g.startswith('TRBV7-5')))
print("TRDV any in Vdb:", sorted(g for g in vg if 'TRDV' in g))
print("TRDJ any in Jdb:", sorted(g for g in jg if 'TRDJ' in g))
print("TRAJ/TRBJ counts in Jdb:", sum(g.startswith('TRAJ') for g in jg), sum(g.startswith('TRBJ') for g in jg))

def resolve(gene, valid):
    if gene in valid: return gene, False
    fb = gene.split('*')[0] + "*01"
    if fb in valid: return fb, True
    return None, None

df = pd.read_parquet(SP/"atlas_clonotypes.parquet")
print("\nparquet rows:", len(df), "cols:", list(df.columns))
print("dtypes:\n", df.dtypes)
CLON = ['vj_aa','vj_v','vj_j','vdj_aa','vdj_v','vdj_j']
print("unique 6-tuple clonotypes in parquet:", len(df.drop_duplicates(CLON)))
print("any 'nan' strings in gene cols:", {c:int((df[c].astype(str)=='nan').sum()) for c in CLON})
print("any nulls:", {c:int(df[c].isna().sum()) for c in CLON})
