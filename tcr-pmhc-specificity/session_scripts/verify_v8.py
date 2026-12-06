import re, csv
from pathlib import Path
import pandas as pd
SP = Path("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
TD=Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock")
CSV="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv"
vg=set()
with open(TD/"tcrdock/db/new_human_vg_alignments_v1.tsv") as f:
    for r in csv.DictReader(f,delimiter='\t'): vg.add(r['v_gene'])
def resolve(g,v):
    if g in v: return g,False
    fb=g.split('*')[0]+"*01"
    return (fb,True) if fb in v else (None,None)
COMBINED=r'_?(?<![/\w])?(DV\d+)'
BOTH=[(r'_(DV\d+)',r'/\1'), (r'(?<=[0-9])(DV[0-9]+)',r'/\1')]
def apply_both(s):
    for p,r in BOTH: s=re.sub(p,r,s)
    return s
SIMPLE=lambda s: re.sub(r'(?<=[0-9_])(DV[0-9]+)', r'/\1', s).replace('_/','/')

names = set()
v=pd.read_csv(CSV)
for col in ['TRAV_IMGT','TRAV_vdjdb','TRBV_IMGT','TRBV_vdjdb']:
    names |= {x for x in v[col].dropna().astype(str) if 'DV' in x}
cl=pd.read_parquet(SP/"atlas_clonotypes.parquet", columns=['vj_v','vdj_v'])
names |= {x for x in set(cl['vj_v'])|set(cl['vdj_v']) if 'DV' in x}
print("all DV-containing names across atlas + csv:", len(names))
bad_both=[]; bad_simple=[]
for n in sorted(names):
    b=apply_both(n); s=SIMPLE(n)
    rb=resolve(b,vg)[0]; rs=resolve(s,vg)[0]
    if rb is None: bad_both.append((n,b))
    if rs is None: bad_simple.append((n,s))
    print(f"{n:22s} both->{b:22s} {str(resolve(b,vg)[0]):22s} | simple->{s:22s} {resolve(s,vg)[0]}")
print("\nunresolved with BOTH-regexes:", bad_both)
print("unresolved with SIMPLE combined:", bad_simple)
# how many csv rows carry an underscore DV TRAV
u=v['TRAV_IMGT'].dropna().astype(str).str.contains('_DV')
print("\ncsv rows with underscore-DV TRAV_IMGT:", int(u.sum()), "of", len(v))
