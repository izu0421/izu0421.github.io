#!/usr/bin/env python3
"""Parse the netMHCpan-4.1 peptide-mode output for the four SARS-CoV-2 HLAs and
join %Rank_EL / %Rank_BA / Aff(nM) onto the 2_3 prediction table.

netMHCpan 4.1, run as:  netMHCpan -p -BA -a HLA-<allele> -f <allele>.pep
  %Rank_EL  eluted-ligand rank  (the standard "netMHCpan rank"); SB <0.5, WB <2.0
  %Rank_BA  binding-affinity rank
  Aff(nM)   predicted affinity
"""
import re
from pathlib import Path
import pandas as pd

SC = Path("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/"
          "-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/"
          "0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
ND = SC / "netmhc"
D = Path("/home/yzy21/rfs/rfs-teichlab-nfs-iCNyzSAaucw/lmd76/code_hpc/data")

ROW = re.compile(r"^\s*\d+\s+HLA-")
rows = []
for f in sorted(ND.glob("HLA-*.out")):
    for line in f.read_text().splitlines():
        if not ROW.match(line):
            continue
        p = line.split()
        # Pos MHC Peptide Core Of Gp Gl Ip Il Icore Identity Score_EL %Rank_EL
        # Score_BA %Rank_BA Aff(nM) [BindLevel...]
        rows.append({
            "HLA": p[1].replace("HLA-", ""),
            "Peptide": p[2],
            "Score_EL": float(p[11]), "Rank_EL": float(p[12]),
            "Score_BA": float(p[13]), "Rank_BA": float(p[14]),
            "Aff_nM": float(p[15]),
            "BindLevel": ("SB" if "<= SB" in line else "WB" if "<= WB" in line else "NB"),
        })

nm = pd.DataFrame(rows)
assert len(nm) == 1037, len(nm)
assert not nm.duplicated(["HLA", "Peptide"]).any()
print(f"parsed {len(nm)} (HLA, peptide) predictions")

# carry the protein-of-origin annotation over from the source file
src = pd.read_csv(D / "tcr_pmhc_with_bulk_val_sars_cov_2.csv",
                  header=[0, 1], low_memory=False)["netMHCpan"]
src = (src.dropna(subset=["Peptide", "HLA"])[["HLA", "Peptide", "Identity", "Position"]]
          .drop_duplicates(["HLA", "Peptide"]))
nm = nm.merge(src, on=["HLA", "Peptide"], how="left")

out = Path("dt_out/sars_cov2_analysis/netmhcpan41_sarscov2_ranks.tsv")
nm.to_csv(out, sep="\t", index=False)
print(f"wrote -> {out}\n")

print("=== binder calls per HLA (netMHCpan EL rank: SB <0.5, WB <2.0) ===")
print(pd.crosstab(nm.HLA, nm.BindLevel).to_string())
print("\n=== %Rank_EL distribution per HLA ===")
print(nm.groupby("HLA").Rank_EL.describe()[["count", "min", "25%", "50%", "75%", "max"]].round(3).to_string())

# join onto 2_3
q = pd.read_csv("dt_out/sars_cov2_analysis/"
                "SARS_CoV_2_enriched_interim_analysis2_w_pae_w_prediction.csv",
                low_memory=False)
before = len(q)
q = q.merge(nm.rename(columns={"HLA": "mhc", "Peptide": "peptide"}),
            on=["mhc", "peptide"], how="left")
assert len(q) == before, "join changed the row count"
qq = q[q.dataset == "query_COVID"]
print(f"\n2_3 query rows: {len(qq)}, with a netMHCpan rank: {qq.Rank_EL.notna().sum()} "
      f"({qq.Rank_EL.isna().sum()} missing)")

outq = Path("dt_out/sars_cov2_analysis/"
            "SARS_CoV_2_enriched_w_predictions_w_netmhcpan.csv")
q.to_csv(outq, index=False)
print(f"wrote -> {outq}")

print("\n=== does our TCR score relate to pMHC binding strength? ===")
from scipy import stats
for hla, g in qq.dropna(subset=["Rank_EL"]).groupby("mhc"):
    r = stats.spearmanr(g.Rank_EL, g.prediction)
    print(f"  {hla}: Spearman(Rank_EL, prediction) rho={r.statistic:+.3f} "
          f"p={r.pvalue:.2e}  n={len(g)}")
