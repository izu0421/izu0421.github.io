import re, statistics, datetime
from pathlib import Path
pat = re.compile(r'^[A-Z][a-z]{2} [A-Z][a-z]{2} +\d+ \d{2}:\d{2}:\d{2} [A-Z]{2,4} \d{4}$', re.M)
def to_dt(s):
    p=s.split(); return datetime.datetime.strptime(' '.join(p[:4]+[p[5]]), '%a %b %d %H:%M:%S %Y')
base = Path('/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/tcrdock/dt_out/SARS_CoV_2_enriched_4001_5500_0_2375')
outs = sorted(base.glob('log/*.out'))
walls=[]; ndone=0; nfail=0
for o in outs:
    t=o.read_text(errors='replace'); ds=pat.findall(t)
    ok = '=== Done ===' in t or '=== done' in t.lower()
    if len(ds)>=2 and ok:
        walls.append((to_dt(ds[-1])-to_dt(ds[0])).total_seconds()); ndone+=1
    else: nfail+=1
print(f"UNBATCHED {base.name}: .out {len(outs)}, completed {ndone}, not-completed {nfail}")
print(f"  wall median {statistics.median(walls):.0f}s mean {statistics.mean(walls):.1f}s min {min(walls):.0f} max {max(walls):.0f}")
print(f"  total GPU-h {sum(walls)/3600:.2f}  -> {sum(walls)/ndone:.1f} GPU-s/struct, {3600*ndone/sum(walls):.1f} struct/GPU-h")
over = sum(1 for w in walls if w>=480)
print(f"  jobs with wall >= 480s (the 8min cap): {over}")
# solo inference Time: lines
tms=[]
for p in base.glob('*/predict.log'):
    t=p.read_text(errors='replace')
    m=re.findall(r'^Time:\s*([\d.]+)', t, re.M)
    if m: tms.append(float(m[-1]))
print(f"  solo inference Time: n={len(tms)} median {statistics.median(tms):.1f} mean {statistics.mean(tms):.1f} min {min(tms):.1f} max {max(tms):.1f}")
# batched inference times
b = Path('/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/tcrdock/dt_out/immrep22_immrep23')
tms2=[]; mls=[]
for p in b.glob('complex_*/predict.log'):
    t=p.read_text(errors='replace')
    m=re.findall(r'^Time:\s*([\d.]+)', t, re.M)
    if m: tms2.append(float(m[-1]))
    ml=re.findall(r'max_len\s*[:=]?\s*(\d+)', t)
    if ml: mls.append(int(ml[0]))
print(f"BATCHED immrep22: Time: n={len(tms2)} median {statistics.median(tms2):.1f} mean {statistics.mean(tms2):.1f} min {min(tms2):.1f} max {max(tms2):.1f}")
if mls: print(f"  max_len n={len(mls)} median {statistics.median(mls)} min {min(mls)} max {max(mls)}")
