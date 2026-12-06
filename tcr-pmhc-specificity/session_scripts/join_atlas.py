#!/usr/bin/env python3
"""Join the 117 folded+scored atlas complexes back onto the TCRdist match table.

complex_name is "<EPI>_atlas_<i>" with i indexing WITHIN the epitope, so it is not a
key on its own. The (CDR3a, CDR3b) pair is not a key either: two pairs of rows differ
only by a TRAV9-2 allele call. Join on the full V/J + CDR3 + epitope tuple and verify
the join is 1:1.
"""
import numpy as np, pandas as pd

SCRATCH = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
d = pd.read_csv(f"{SCRATCH}/atlas_scored_raw.tsv", sep="\t")
m = pd.read_csv("dt_out/atlas_sarscov2/atlas_tcrdist_matches_lt35.tsv", sep="\t")

DCOL = ["va", "ja", "cdr3a", "vb", "jb", "cdr3b", "peptide"]
MCOL = ["v_a_gene", "j_a_gene", "cdr3_a_aa", "v_b_gene", "j_b_gene", "cdr3_b_aa",
        "nearest_epitope"]
d["_k"] = d[DCOL].astype(str).agg("|".join, axis=1)
m["_k"] = m[MCOL].astype(str).agg("|".join, axis=1)

assert d._k.is_unique, "folded key not unique"
assert m._k.is_unique, "match-table key not unique"
assert set(d._k) == set(m._k), (
    f"keys disagree: {len(set(m._k) - set(d._k))} in the match table but unfolded, "
    f"{len(set(d._k) - set(m._k))} folded but absent from the match table")
print(f"1:1 join verified on (V/J + CDR3 + epitope): {len(m)} rows, no leftovers")

KEEP = ["complex_name", "mhc", "prediction", "prediction_sd", "pmhc_tcr_pae",
        "model_2_ptm_ft4_plddt", "model_2_ptm_ft4_pae_0_2", "model_2_ptm_ft4_pae_0_3"]
j = (m.merge(d[KEEP + ["_k"]], on="_k", validate="1:1")
       .drop(columns="_k")
       .sort_values("prediction", ascending=False)
       .reset_index(drop=True))

out = "dt_out/atlas_sarscov2/atlas_tcrdist_matches_lt35_folded_scored.tsv"
j.to_csv(out, sep="\t", index=False)
print(f"wrote {len(j)} rows x {j.shape[1]} cols -> {out}")
nuniq = j[["cdr3_a_aa", "cdr3_b_aa"]].drop_duplicates().shape[0]
print(f"({nuniq} distinct CDR3 pairs; 2 pairs are duplicated by a TRAV9-2 allele call)\n")

print("=== prediction by epitope ===")
print(j.groupby("nearest_epitope")["prediction"]
       .agg(["count", "mean", "median", "max"]).round(3).to_string())

print("\n=== calls at the 0.4 / 0.6 cutoffs ===")
b = pd.cut(j.prediction, [-np.inf, 0.4, 0.6, np.inf],
           labels=["negative", "maybe", "positive"])
print(pd.crosstab(j.nearest_epitope, b).to_string())

print("\n=== does the score track TCRdist to the known binder? ===")
for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 36)]:
    s = j[(j.tcrdist_min >= lo) & (j.tcrdist_min < hi)]
    if len(s):
        print(f"  tcrdist {lo:2d}-{hi:2d}: n={len(s):3d}  mean pred={s.prediction.mean():.3f}")
print(f"  Pearson r(tcrdist, prediction) = {np.corrcoef(j.tcrdist_min, j.prediction)[0,1]:+.3f}")
print("  within TTD only            = "
      f"{np.corrcoef(*j[j.nearest_epitope=='TTDPSFLGRY'][['tcrdist_min','prediction']].values.T)[0,1]:+.3f}")
print("  within YLQ only            = "
      f"{np.corrcoef(*j[j.nearest_epitope=='YLQPRTFLL'][['tcrdist_min','prediction']].values.T)[0,1]:+.3f}")

print("\n=== top 15 by prediction ===")
cols = ["cdr3_a_aa", "cdr3_b_aa", "nearest_epitope", "tcrdist_min", "in_covid",
        "n_cells", "n_donors", "prediction", "pmhc_tcr_pae"]
print(j[cols].head(15).round(3).to_string(index=False))

# ---------------------------------------------------------------------------
# The raw score is NOT comparable across epitopes: in the screen itself the
# TTD positives average 0.486 and the YLQ positives 0.316, so a single global
# cutoff would call almost every YLQ neighbour "negative" for a reason that has
# nothing to do with that TCR. Calibrate each atlas TCR against the screen's
# OWN non-binders for the same epitope instead.
# ---------------------------------------------------------------------------
s = pd.read_csv("dt_out/ttd_validation_predictions.tsv", sep="\t")

pct_neg, pct_pos = [], []
for ep, x in zip(j.nearest_epitope, j.prediction):
    e = s[s.peptide == ep]
    neg = e.loc[e.neg == 1, "prediction"].values
    pos = e.loc[e.pos == 1, "prediction"].values
    pct_neg.append((neg < x).mean() * 100)
    pct_pos.append((pos < x).mean() * 100)

j["pct_of_screen_nonbinders_below"] = np.round(pct_neg, 1)
j["pct_of_screen_binders_below"]    = np.round(pct_pos, 1)
j = j.sort_values("pct_of_screen_nonbinders_below", ascending=False).reset_index(drop=True)
j.to_csv(out, sep="\t", index=False)
print(f"\nre-wrote with per-epitope calibration -> {out}")

print("\n=== calibrated: % of that epitope's screen NON-binders scoring below each atlas TCR ===")
for ep in ["TTDPSFLGRY", "YLQPRTFLL"]:
    v = j.loc[j.nearest_epitope == ep, "pct_of_screen_nonbinders_below"]
    print(f"  {ep}: n={len(v)}  median={v.median():.0f}%  "
          f">90%: {(v > 90).sum()}  >75%: {(v > 75).sum()}  >50%: {(v > 50).sum()}")

print("\n=== top 20 after per-epitope calibration ===")
cols = ["cdr3_a_aa", "cdr3_b_aa", "nearest_epitope", "tcrdist_min", "in_covid",
        "n_cells", "n_donors", "prediction", "pct_of_screen_nonbinders_below"]
print(j[cols].head(20).round(3).to_string(index=False))
