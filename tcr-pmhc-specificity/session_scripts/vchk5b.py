import pandas as pd
SP='/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/'
v = pd.read_csv('/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv')
c = pd.read_parquet(SP+'atlas_clonotypes.parquet')
va, vb = 'cdr3_alpha_aa','cdr3_beta_aa'
print("unique (a,b) in val:", v.drop_duplicates([va,vb]).shape[0])
vp = set(zip(v[va], v[vb])); ap = set(zip(c['vj_aa'], c['vdj_aa']))
inter = vp & ap
print("exact (cdr3a,cdr3b) overlap pairs:", len(inter))
cov = c[c['pathogen']=='SARS-CoV-2']
print("overlap within SARS-CoV-2 atlas subset:", len(vp & set(zip(cov['vj_aa'], cov['vdj_aa']))))
print("beta-only overlap (unique beta seqs):", len(set(v[vb]) & set(c['vdj_aa'])))
print("alpha-only overlap (unique alpha seqs):", len(set(v[va]) & set(c['vj_aa'])))
# SWAPPED-chain sanity check: does matching alpha->vdj_aa give a bigger overlap? (would indicate chain mixup)
print("SWAP check: val alpha vs atlas BETA:", len(set(v[va]) & set(c['vdj_aa'])), " val beta vs atlas ALPHA:", len(set(v[vb]) & set(c['vj_aa'])))
vm = v[[ (a,b) in inter for a,b in zip(v[va], v[vb])]]
print("\nmatched validation ROWS:", len(vm))
print(vm.groupby(['epitope_aa','hla_long']).size().to_dict())
print("labels of matched rows:", {k:int(vm[k].sum()) for k in ['pos','neg','ambiguous']})
sv = vm[vm['epitope_aa'].isin(['YLQPRTFLL','TTDPSFLGRY'])]
print("matched rows w/ SARS-CoV-2 epitope:", len(sv), "unique pairs:", len(set(zip(sv[va],sv[vb]))))
print(sv.groupby('epitope_aa')[['pos','neg','ambiguous']].sum())
