import glob, os, re, statistics, datetime
from pathlib import Path

def parse_dates(txt):
    # "Wed Sep 30 16:52:48 BST 2026"
    pat = re.compile(r'^[A-Z][a-z]{2} [A-Z][a-z]{2} +\d+ \d{2}:\d{2}:\d{2} [A-Z]{2,4} \d{4}$', re.M)
    return pat.findall(txt)

def to_dt(s):
    parts = s.split()
    # drop tz
    s2 = ' '.join(parts[:4] + [parts[5]])
    return datetime.datetime.strptime(s2, '%a %b %d %H:%M:%S %Y')

for run in ['immrep22_immrep23', 'immrep25_remaining_negatives']:
    base = Path('/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/tcrdock/dt_out')/run
    outs = sorted(base.glob('log/*.out'))
    walls=[]; done_tot=0; skip_tot=0; nclean=0; bad=[]
    for o in outs:
        t = o.read_text(errors='replace')
        ds = parse_dates(t)
        nd = t.count('=== done ')
        ns = t.count('skipping ')
        batchdone = '=== batch' in t and ' done ===' in t
        if len(ds)>=2 and batchdone:
            w = (to_dt(ds[-1])-to_dt(ds[0])).total_seconds()
            walls.append(w); done_tot+=nd; skip_tot+=ns; nclean+=1
        else:
            bad.append((o.name, len(ds), nd, ns, batchdone))
    tot_gpu_h = sum(walls)/3600
    print(f"== {run}")
    print(f"  .out files: {len(outs)}  clean(2 dates + batch-done): {nclean}  not clean: {len(bad)}")
    if bad[:5]: print("   examples not clean:", bad[:5])
    print(f"  '=== done ' lines total: {done_tot}   'skipping ' lines total: {skip_tot}")
    print(f"  wall: median {statistics.median(walls):.0f}s mean {statistics.mean(walls):.0f}s min {min(walls):.0f} max {max(walls):.0f}")
    print(f"  total GPU-hours: {tot_gpu_h:.2f}")
    if done_tot:
        print(f"  GPU-s per structure: {sum(walls)/done_tot:.2f}  -> {3600*done_tot/sum(walls):.1f} struct/GPU-h")
    # complex dirs
    cdirs = [d for d in base.iterdir() if d.is_dir() and d.name not in ('log',) and not d.name.startswith('batch_')]
    bdirs = [d for d in base.iterdir() if d.is_dir() and d.name.startswith('batch_')]
    print(f"  complex dirs: {len(cdirs)}  batch dirs: {len(bdirs)}")
    npred = sum(1 for d in cdirs if any(d.glob('pred_*_final.tsv')))
    print(f"  complex dirs with pred_*_final.tsv: {npred}")
    print()
