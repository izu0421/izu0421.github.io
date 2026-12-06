import csv
from pathlib import Path
import pandas as pd
SP = Path("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
TD = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock")
jg=set()
with open(TD/"tcrdock/tcrdist/db/combo_xcr_w_mouse_and_human.tsv") as f:
    for r in csv.DictReader(f, delimiter='\t'):
        if r['organism']=='human' and r['chain'] in ('A','B') and r['region']=='J': jg.add(r['id'])
vg=set()
with open(TD/"tcrdock/db/new_human_vg_alignments_v1.tsv") as f:
    for r in csv.DictReader(f, delimiter='\t'): vg.add(r['v_gene'])
VALID={'vj_v':vg,'vdj_v':vg,'vj_j':jg,'vdj_j':jg}
def resolve(g,valid):
    if g in valid: return g,False
    fb=g.split('*')[0]+"*01"
    if fb in valid: return fb,True
    return None,None

df=pd.read_parquet(SP/"atlas_clonotypes.parquet")
N=len(df)
PRE=r'_(DV\d+)'; NEW=r'(?<=[0-9])(DV[0-9]+)'

for mode in ['raw','precedent','fixed']:
    d=df.copy()
    if mode=='precedent':
        for c in ['vj_v','vdj_v']: d[c]=d[c].str.replace(PRE,r'/\1',regex=True)
    if mode=='fixed':
        for c in ['vj_v','vdj_v']: d[c]=d[c].str.replace(NEW,r'/\1',regex=True)
    print(f"\n########## MODE={mode} ##########")
    maps={}
    for c in ['vj_v','vj_j','vdj_v','vdj_j']:
        names=sorted(set(d[c]))
        ex=fb=bad=0; badn=[]; m={}
        for n in names:
            g,u=resolve(n,VALID[c]); m[n]=g
            if g is None: bad+=1; badn.append(n)
            elif u: fb+=1
            else: ex+=1
        maps[c]=m
        lbl={'vj_v':'va(TRAV)','vj_j':'ja(TRAJ)','vdj_v':'vb(TRBV)','vdj_j':'jb(TRBJ)'}[c]
        print(f"{lbl}: distinct={len(names)} exact={ex} fb={fb} bad={bad} {badn}")
        # clonotype-level fallback usage
        fbm={n:(resolve(n,VALID[c])[1] is True) for n in names}
        print(f"   clonotypes using *01 fallback: {int(d[c].map(fbm).sum())} ({d[c].map(fbm).mean()*100:.2f}%)")
    ok=pd.Series(True,index=d.index)
    for c in maps: ok &= d[c].map(lambda x,m=maps[c]: m[x] is not None)
    print(f"ALL: pass {int(ok.sum())}/{N} = {ok.mean()*100:.4f}%  fail {int((~ok).sum())}")
    for c in maps:
        bc=d[c].map(lambda x,m=maps[c]: m[x] is None)
        if bc.sum(): print(f"   fail on {c}: {int(bc.sum())}")
    cov=d['pathogen']=='SARS-CoV-2'
    print(f"COVID subset rows: {int(cov.sum())}  pass {int(ok[cov].sum())}/{int(cov.sum())} = {ok[cov].mean()*100:.4f}%  fail {int((~ok[cov]).sum())}")
    for c in maps:
        bc=d.loc[cov,c].map(lambda x,m=maps[c]: m[x] is None)
        if bc.sum():
            print(f"   covid fail on {c}: {int(bc.sum())}  ", d.loc[cov&bc,c].value_counts().to_dict())

# DV census raw
print("\n########## DV census (raw) ##########")
for c in ['vj_v','vdj_v']:
    u=set(df[c])
    sl=sorted(g for g in u if '/DV' in g); un=sorted(g for g in u if '_DV' in g)
    bare=sorted(g for g in u if 'DV' in g and '/DV' not in g and '_DV' not in g)
    print(f"{c}: slash={len(sl)} {sl}")
    print(f"{c}: underscore={len(un)} {un}")
    print(f"{c}: bare/other-DV={len(bare)} {bare}")
    print(f"   clonotypes with /DV: {int(df[c].isin(sl).sum())}; with bare-DV: {int(df[c].isin(bare).sum())}")
    print("   per-name bare counts:", df.loc[df[c].isin(bare),c].value_counts().to_dict())
