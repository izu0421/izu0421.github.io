import re, datetime
from pathlib import Path
pat = re.compile(r'^[A-Z][a-z]{2} [A-Z][a-z]{2} +\d+ \d{2}:\d{2}:\d{2} [A-Z]{2,4} \d{4}$', re.M)
def to_dt(s):
    p=s.split(); return datetime.datetime.strptime(' '.join(p[:4]+[p[5]]), '%a %b %d %H:%M:%S %Y')
B=Path('/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/tcrdock/dt_out/SARS_CoV_2_enriched_4001_5500_0_2375')
for o in sorted((B/'log').glob('*.out')):
    t=o.read_text(errors='replace')
    if '=== Done ===' not in t:
        ds=pat.findall(t)
        w = (to_dt(ds[-1])-to_dt(ds[0])).total_seconds() if len(ds)>=2 else None
        err = o.with_suffix('').name
        e = o.parent/(o.name.replace('.o','.e'))
        etail = ''
        # find matching .err
        for cand in o.parent.glob(o.name.split('.o')[0]+'.e*'):
            etail = cand.read_text(errors='replace')[-300:].replace('\n',' | ')
        print(f"{o.name}: dates={len(ds)} wall={w} err_tail={etail[:260]}")
