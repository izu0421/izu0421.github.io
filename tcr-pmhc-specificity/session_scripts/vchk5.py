import pandas as pd
SP='/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/'
v = pd.read_csv('/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv')
print("val cols:", list(v.columns))
c = pd.read_parquet(SP+'atlas_clonotypes.parquet')
# find cdr3 col names in v
cand=[x for x in v.columns if 'cdr3' in x.lower()]
print("cdr3 cols:", cand)
va, vb = 'cdr3a','cdr3b'
vp = set(zip(v[va], v[vb]))
ap = set(zip(c['vj_aa'], c['vdj_aa']))
inter = vp & ap
print("exact (cdr3a,cdr3b) overlap pairs:", len(inter))
cov = c[c['pathogen']=='SARS-CoV-2']
apc = set(zip(cov['vj_aa'], cov['vdj_aa']))
print("overlap within SARS-CoV-2 atlas subset:", len(vp & apc))
print("beta-only overlap:", len(set(v[vb]) & set(c['vdj_aa'])))
print("alpha-only overlap:", len(set(v[va]) & set(c['vj_aa'])))
# which epitopes do the 108 matched validation rows belong to
vm = v[[ (a,b) in inter for a,b in zip(v[va], v[vb])]]
print("\nmatched validation ROWS:", len(vm))
print(vm.groupby(['epitope_aa','hla_long']).size().to_dict())
print("label split of matched rows:", {k:int(vm[k].sum()) for k in ['pos','neg','ambiguous']})
# SARS-CoV-2 epitopes only
sv = vm[vm['epitope_aa'].isin(['YLQPRTFLL','TTDPSFLGRY'])]
print("matched rows with a SARS-CoV-2 epitope:", len(sv), "unique pairs:", len(set(zip(sv[va],sv[vb]))))
print(sv.groupby(['epitope_aa'])[['pos','neg','ambiguous']].sum().to_dict())
