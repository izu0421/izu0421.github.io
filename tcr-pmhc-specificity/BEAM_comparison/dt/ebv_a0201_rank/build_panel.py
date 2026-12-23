"""EBV x HLA-A*02:01 panel + TCRdock targets for BEAM_R06-R10."""
import pandas as pd, numpy as np
R="<REPO>/"
O="<DATA>/"

# ---- 1. the 905 filtered NetMHCpan peptides used by the earlier EBV deploy run ----
d=pd.read_csv(R+"BEAM_comparison/dt/tcr_pMHC_CMV_EBV_flu_restricted_motifs_sampled_2_nonBEAM_TCRs_per_motif.csv",
              low_memory=False)
u=d[["Peptide","HLA","Pathogen","Identity","Position"]].drop_duplicates()
lib=u[(u.Pathogen=="EBV")&(u.HLA=="A*02:01")].copy()
lib=lib.rename(columns={"Peptide":"peptide","Identity":"protein","Position":"position"})
lib["panel_source"]="netmhcpan_filtered"
lib=lib[["peptide","protein","position","panel_source"]].drop_duplicates("peptide")
print(f"filtered NetMHCpan EBV A*02:01 library : {len(lib)} peptides")

# ---- 2. canonical epitopes with real TCR evidence (IEDB, A*02:01-tagged) ----
IEDB={"YVLDHLIVV":"BRLF1","GLCTLVAML":"BMLF1","FLYALALLL":"LMP2A","CLGGLLTMV":"LMP2A",
      "LLDFVRFMGV":"EBNA3A","RPPIFIRRL":"EBNA3A","YLLEMLWRL":"LMP1","YLQQNWWTL":"BZLF1",
      "LIVAAIVFI":"LMP2A","WQLLAFFLA":"LMP2A"}
can=pd.DataFrame({"peptide":list(IEDB),"protein":list(IEDB.values()),
                  "position":np.nan,"panel_source":"iedb_canonical"})
new=can[~can.peptide.isin(lib.peptide)]
print(f"IEDB canonical EBV A*02:01 epitopes    : {len(can)} ({len(can)-len(new)} already in the library)")
print(f"  added: {sorted(new.peptide)}")

P=pd.concat([lib,new],ignore_index=True).drop_duplicates("peptide").reset_index(drop=True)
P["peptide_len"]=P.peptide.str.len()
P.to_csv("ebv_a0201_panel.tsv",sep="\t",index=False)
print(f"\nPANEL: {len(P)} peptides | lengths {dict(P.peptide_len.value_counts().sort_index())}")

# ---- 3. the five receptors ----
T=pd.read_csv(O+"beam_11_tcrs_vj.csv")
T=T[T.line.isin([f"BEAM_R{i:02d}" for i in range(6,11)])].reset_index(drop=True)
print(f"\nTCRs: {list(T.line)}")

# ---- 4. the TCRdock targets file ----
rows=[]
for _,t in T.iterrows():
    for _,p in P.iterrows():
        rows.append(dict(pdbid=f"{t.line}_{p.peptide}",organism="human",mhc_class=1,
                         mhc="A*02:01",peptide=p.peptide,va=t.va,ja=t.ja,cdr3a=t.cdr3a,
                         vb=t.vb,jb=t.jb,cdr3b=t.cdr3b))
G=pd.DataFrame(rows)[["pdbid","organism","mhc_class","mhc","peptide","va","ja","cdr3a","vb","jb","cdr3b"]]
G.to_csv("tcrdock_targets_R06_R10_EBV_A0201.tsv",sep="\t",index=False)
print(f"\nTARGETS: {len(G):,} complexes = {len(T)} TCRs x {len(P)} peptides")
print(f"  -> tcrdock_targets_R06_R10_EBV_A0201.tsv")
print(f"  est. {len(G)*30/3600:.0f} GPU-hours at 30 s/fold, "
      f"{len(G)*30/3600/3:.0f} h across 3 GPUs")
print("\nfirst rows:")
print(G.head(3).to_string(index=False))
