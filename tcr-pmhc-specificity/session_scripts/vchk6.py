import re, datetime, statistics
from pathlib import Path
root = Path('/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/tcrdock/dt_out')
pat = re.compile(r'^[A-Z][a-z]{2} [A-Z][a-z]{2} +\d+ \d{2}:\d{2}:\d{2} [A-Z]{2,4} \d{4}$', re.M)
def to_dt(s):
    p=s.split(); return datetime.datetime.strptime(' '.join(p[:4]+[p[5]]), '%a %b %d %H:%M:%S %Y')
grand_struct=0; grand_h=0.0
for d in sorted(root.iterdir()):
    if not d.is_dir(): continue
    outs = sorted((d/'log').glob('*.out')) if (d/'log').is_dir() else []
    npred = sum(1 for p in d.glob('*/pred_*_final.tsv'))
    walls=[]
    for o in outs:
        t=o.read_text(errors='replace'); ds=pat.findall(t)
        if len(ds)>=2:
            w=(to_dt(ds[-1])-to_dt(ds[0])).total_seconds()
            if 0 < w < 100000: walls.append(w)
    h=sum(walls)/3600
    grand_struct+=npred; grand_h+=h
    print(f"{d.name:55s} outs={len(outs):5d} final_tsv={npred:6d} GPU-h={h:9.2f}")
print(f"\nTOTAL across all dt_out run dirs: {grand_struct:,} structures with pred_*_final.tsv, {grand_h:,.1f} GPU-hours (from log date pairs)")
print(f"report claimed: 14,430 structures, ~314 GPU-hours ('every TCRdock run on disk so far')")
print(f"ratio scenario(c) 24819 GPU-h / real total = {24819/grand_h:.1f}x  (report said 79x)")
