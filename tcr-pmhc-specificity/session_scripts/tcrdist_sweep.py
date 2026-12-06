import pandas as pd, numpy as np, time, warnings
warnings.filterwarnings("ignore")
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
B="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison"
tcr=pd.read_parquet(f"{SP}/atlas_tcr_aggregated.parquet")
ttd=pd.read_csv(f"{B}/ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv",low_memory=False)
COVID=["YLQPRTFLL","TTDPSFLGRY"]
COLS=["v_a_gene","j_a_gene","cdr3_a_aa","v_b_gene","j_b_gene","cdr3_b_aa","count"]
q=ttd[(ttd.epitope_aa.isin(COVID))&(ttd.pos==1)].rename(columns={
    "TRAV_IMGT":"v_a_gene","TRAJ_IMGT":"j_a_gene","cdr3_alpha_aa":"cdr3_a_aa",
    "TRBV_IMGT":"v_b_gene","TRBJ_IMGT":"j_b_gene","cdr3_beta_aa":"cdr3_b_aa"}).copy()
for c in ["v_a_gene","v_b_gene"]: q[c]=q[c].str.replace(r'_(DV\d+)',r'/\1',regex=True)
q["count"]=1
a=tcr.rename(columns={"vj_aa":"cdr3_a_aa","vj_v":"v_a_gene","vj_j":"j_a_gene",
                      "vdj_aa":"cdr3_b_aa","vdj_v":"v_b_gene","vdj_j":"j_b_gene"}).copy()
for c in ["v_a_gene","v_b_gene"]:
    a[c]=a[c].str.replace(r'(?<=[0-9])(DV[0-9]+)',r'/\1',regex=True)
a["count"]=1
from tcrdist.repertoire import TCRrep
ref=TCRrep(cell_df=q[COLS].copy(),organism="human",chains=["alpha","beta"],
           deduplicate=False,compute_distances=False)
valid=set(ref.all_genes["human"].keys())
ok=(a.v_a_gene.isin(valid)&a.j_a_gene.isin(valid)&a.v_b_gene.isin(valid)&a.j_b_gene.isin(valid))
print(f"atlas {len(a):,}; dropped {int((~ok).sum()):,} with unknown genes", flush=True)
a=a[ok].reset_index(drop=True)
CH=50000; mins=np.full(len(a),10**6,dtype=np.int32); amin=np.zeros(len(a),dtype=np.int32)
t0=time.time()
for s in range(0,len(a),CH):
    sub=a.iloc[s:s+CH]
    tr=TCRrep(cell_df=sub[COLS].copy(),organism="human",chains=["alpha","beta"],
              deduplicate=False,compute_distances=False)
    tr.compute_rect_distances(df=tr.clone_df, df2=ref.clone_df, store=False)
    D=tr.rw_alpha+tr.rw_beta
    mins[s:s+len(sub)]=D.min(axis=1); amin[s:s+len(sub)]=D.argmin(axis=1)
    print(f"  {s+len(sub):,}/{len(a):,}  {time.time()-t0:.0f}s", flush=True)
a["tcrdist_min"]=mins
a["nearest_idx"]=amin
qr=ref.clone_df.reset_index(drop=True)
a["nearest_cdr3a"]=qr.cdr3_a_aa.values[amin]; a["nearest_cdr3b"]=qr.cdr3_b_aa.values[amin]
qq=q.reset_index(drop=True)
a["nearest_epitope"]=qq.epitope_aa.values[amin]; a["nearest_tcr_id"]=qq.tcr_id.values[amin]
a.to_parquet(f"{SP}/atlas_tcrdist_to_covid_pos.parquet")
print(f"\ndone in {time.time()-t0:.0f}s -> saved")
for thr in (25,35,50,75,100,150):
    n=int((a.tcrdist_min<thr).sum())
    print(f"  paired TCRdist < {thr:3d}: {n:7,} atlas TCRs ({n/len(a):.4%})")
