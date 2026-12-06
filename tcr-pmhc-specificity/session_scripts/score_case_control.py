#!/usr/bin/env python3
"""Collate the 500 COVID-enriched background folds, score them, and compare
against the 117 TCRdist-matched cases.

cases      : atlas TCRs with paired TCRdist < 35 to a screen-positive SARS-CoV-2 binder
background : atlas TCRs equally COVID-enriched but >= 100 TCRdist from every binder

Both sets are folded against their nearest screened epitope and share the
epitope split (TTD:YLQ = 80:37 and 342:158), so the per-epitope score offset
cannot drive the contrast. Reported pooled AND per epitope.
"""
import json, subprocess, sys
from pathlib import Path
import joblib
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

TD = Path("/home/yzy21/yy/structure/tcrdock")
ROOT = TD / "dt_out/atlas_covid_background"
BEAM = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison")
RNG = np.random.default_rng(0)

# ---- collate ------------------------------------------------------------
files = sorted(ROOT.glob("*/pred_*_final.tsv"))
print(f"found {len(files)} / 500 result files")
if len(files) < 500:
    print("INCOMPLETE - stopping"); sys.exit(1)
bg = pd.concat([pd.read_csv(f, sep="\t") for f in files], ignore_index=True, sort=False)
raw = ROOT / "collated_results.tsv"
bg.to_csv(raw, sep="\t", index=False)

wp = ROOT / "collated_results_w_pae.tsv"
subprocess.run([sys.executable,
                "/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock/add_pmhc_tcr_pae_to_tsvfile.py",
                "--infile", str(raw), "--outfile", str(wp), "--clobber"], check=True)
bg = pd.read_csv(wp, sep="\t")
print(f"collated {len(bg)} rows -> {wp}")

# ---- score --------------------------------------------------------------
PREFIX = BEAM / "dt_out/res_af2_v4_allimmrep"
models = joblib.load(PREFIX.with_suffix(".joblib"))
FEATURES = json.loads(PREFIX.with_suffix(".meta.json").read_text())["features"]
assert not [f for f in FEATURES if f not in bg.columns]
bg["prediction"] = np.vstack([m.predict_proba(bg[FEATURES])[:, 1] for m in models]).mean(axis=0)
bg["set"] = "background"

cases = pd.read_csv(BEAM / "dt_out/atlas_sarscov2/"
                    "atlas_tcrdist_matches_lt35_folded_scored.tsv", sep="\t")
cases = cases.rename(columns={"nearest_epitope": "peptide"})
cases["set"] = "case"

both = pd.concat([cases[["peptide", "prediction", "set", "tcrdist_min"]],
                  bg[["peptide", "prediction", "set"]].assign(tcrdist_min=np.nan)],
                 ignore_index=True)
out = BEAM / "dt_out/atlas_sarscov2/atlas_case_vs_covid_background_scored.tsv"
bg.to_csv(BEAM / "dt_out/atlas_sarscov2/atlas_covid_background_scored.tsv", sep="\t", index=False)
both.to_csv(out, sep="\t", index=False)
print(f"wrote combined -> {out}\n")

def boot_auc(y, s, n=2000):
    # percentile bootstrap CI for an AUC
    y, s = np.asarray(y), np.asarray(s)
    out = []
    for _ in range(n):
        i = RNG.integers(0, len(y), len(y))
        if len(np.unique(y[i])) > 1:
            out.append(roc_auc_score(y[i], s[i]))
    return np.percentile(out, [2.5, 97.5])

print("=== score by set ===")
print(both.groupby(["peptide", "set"])["prediction"]
        .agg(["count", "mean", "median", "std"]).round(3).to_string())
print()
print("=== can the classifier separate cases from COVID-matched background? ===")
for ep in ["ALL", "TTDPSFLGRY", "YLQPRTFLL"]:
    d = both if ep == "ALL" else both[both.peptide == ep]
    y = (d.set == "case").astype(int)
    a = roc_auc_score(y, d.prediction)
    lo, hi = boot_auc(y, d.prediction)
    print(f"  {ep:12s} n={len(d):4d} ({y.sum()} cases)  AUC={a:.3f} [{lo:.3f}, {hi:.3f}]")
