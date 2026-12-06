import re, statistics
from pathlib import Path
B = Path('/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/tcrdock/dt_out/SARS_CoV_2_enriched_4001_5500_0_2375')
tms=[]
for o in sorted((B/'log').glob('*.out')):
    m = re.findall(r'Time:\s*([\d.]+)', o.read_text(errors='replace'))
    if m: tms.append(float(m[-1]))
print(f"solo inference Time: n={len(tms)} median {statistics.median(tms):.1f} mean {statistics.mean(tms):.1f} min {min(tms):.1f} max {max(tms):.1f}")
# how many rows got predictions?
rows=[d for d in B.iterdir() if d.is_dir() and d.name.startswith('row_')]
npred=sum(1 for d in rows if any(d.glob('pred_*_final.tsv')))
print(f"row dirs {len(rows)}, with pred_*_final.tsv {npred}, missing {len(rows)-npred}")
# batched inference
b=Path('/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/tcrdock/dt_out/immrep22_immrep23')
t2=[]; ml=[]
for p in b.glob('complex_*/predict.log'):
    tx=p.read_text(errors='replace')
    m=re.findall(r'Time:\s*([\d.]+)', tx)
    if m: t2.append(float(m[-1]))
    mm=re.findall(r'max_len\D{0,6}(\d{3,4})', tx)
    if mm: ml.append(int(mm[0]))
print(f"batched(4-way) Time: n={len(t2)} median {statistics.median(t2):.1f} mean {statistics.mean(t2):.1f} min {min(t2):.1f} max {max(t2):.1f}")
print(f"max_len n={len(ml)}", (statistics.median(ml), min(ml), max(ml)) if ml else "")
