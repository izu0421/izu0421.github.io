#!/usr/bin/env python3
import json, re
from pathlib import Path

RAW = r'''
#%%MD
# Atlas TCRs close to a known SARS-CoV-2 binder vs other COVID motifs - scored with **res_af2_v4_allimmrep**

Case/control test of whether the classifier separates atlas TCRs that are
TCRdist-similar to a confirmed SARS-CoV-2 binder from atlas TCRs that are equally
COVID-enriched but sequence-distant from every binder.

- **cases** (117): paired TCRdist < 35 to one of the 328 screen-positive TTD/YLQ
  binders. Selected in `2_4_atlas_sarscov2_prediction.ipynb`.
- **background** (500): paired TCRdist >= 100 from *all* 328 binders, but seen in
  >= 2 distinct COVID-19 donors with >= 80% of the clonotype's cells from COVID
  donors. Selected by `../tcrdock/prepare_atlas_covid_background.py` from 1,809
  candidates, sampled at random (seed 0) rather than taking the expanded tail.

Both sets are folded against their **nearest screened epitope only**, and the
background is stratified to the cases' epitope split (TTD:YLQ = 80:37 and 342:158).

Three things that change how the output here should be read:

- **The raw score is not comparable across epitopes.** In the TCRvdb screen the TTD
  positives average 0.486 and the YLQ positives 0.316, so a single cutoff across both
  epitopes measures the epitope, not the TCR. Every comparison below is reported
  per epitope as well as pooled, and the epitope split is matched by design.
- **Abundance is deliberately not matched** between cases and background. The model's
  23 features are all AF2 structural confidence metrics, which do not depend on how
  many cells a clonotype was observed in, so abundance cannot enter the score.
- **The TTD arm may be circular.** The TTD cases are 98% COVID-patient cells
  (2.17x the atlas background) while the YLQ cases show no enrichment at all (0.92x).
  If TCRvdb's TTD binders were themselves sourced from a COVID cohort overlapping
  this atlas, their TCRdist neighbours are COVID cells by construction. The YLQ arm
  carries no such confound.

#%%CODE
from pathlib import Path
import joblib
import json
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List

from sklearn.metrics import roc_auc_score, roc_curve

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
sns.set_style("whitegrid")
Path("figures").mkdir(exist_ok=True)
Path("dt_out/atlas_sarscov2").mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(0)

CASE_FILE = "../tcrdock/dt_out/atlas_tcrdist_matches/collated_results_w_pae.tsv"
BG_FILE   = "../tcrdock/dt_out/atlas_covid_background/collated_results_w_pae.tsv"
CASE_META = "dt_out/atlas_sarscov2/atlas_tcrdist_matches_lt35.tsv"
BG_META   = "../tcrdock/dt/atlas_covid_background_tcrdock_input.tsv"
SCREEN    = "dt_out/ttd_validation_predictions.tsv"


def load_rf_ensemble(prefix: str):
    # load_rf_ensemble()
    prefix = Path(prefix)
    models = joblib.load(prefix.with_suffix(".joblib"))
    meta = json.loads(prefix.with_suffix(".meta.json").read_text())
    features = meta["features"]
    return models, features


def predict_with_ensemble(ensemble, features, df_new):
    models = ensemble[0] if isinstance(ensemble, tuple) else ensemble
    probas = np.vstack([m.predict_proba(df_new[features])[:, 1] for m in models])
    return probas.mean(axis=0), probas


def boot_ci(y, s, n=2000):
    # percentile bootstrap CI for an AUC
    y, s = np.asarray(y), np.asarray(s)
    out = []
    for _ in range(n):
        i = RNG.integers(0, len(y), len(y))
        if len(np.unique(y[i])) > 1:
            out.append(roc_auc_score(y[i], s[i]))
    return np.percentile(out, [2.5, 97.5])

#%%CODE
model = load_rf_ensemble(prefix = "dt_out/res_af2_v4_allimmrep")
features = model[1]   # take the feature list from the model's meta.json
print(f"{len(model[0])} forests, {len(features)} features")

#%%MD
Load the two folded sets

#%%CODE
case = pd.read_csv(CASE_FILE, sep="\t")
bg   = pd.read_csv(BG_FILE, sep="\t")

case["near_binder"] = True
bg["near_binder"] = False

print(f"cases      : {len(case):4d} folded complexes")
print(f"background : {len(bg):4d} folded complexes")

#%%CODE
df = pd.concat([case, bg], ignore_index=True, sort=False)

missing = [f for f in features if f not in df.columns]
assert not missing, f"missing model features: {missing}"
assert df["complex_name"].is_unique, "complex_name collision between the two sets"

df["epitope"] = df["peptide"]
print(pd.crosstab(df.epitope, df.near_binder))

#%%CODE
p, probas = predict_with_ensemble(ensemble = model, features = features, df_new = df)
df["prediction"] = p
df["prediction_sd"] = probas.std(axis=0)

#%%CODE
df.groupby(["epitope", "near_binder"])["prediction"].agg(["count", "mean", "median", "std"]).round(3)

#%%MD
Selection metadata - TCRdist to the nearest binder and COVID-donor exposure travel
through run_prediction.py from the input TSV, so no join is needed. Only
`covid_donors` / `frac_covid_cells` (background-only) and `in_covid` (cases-only)
are set for one set and NaN for the other.

#%%CODE
PASSTHROUGH = ["tcrdist_min", "n_cells", "n_donors", "nearest_tcr_id"]
missing = [c for c in PASSTHROUGH if c not in df.columns]
assert not missing, f"TCRdock did not pass through: {missing}"
assert df.tcrdist_min.notna().all(), "some rows lost their TCRdist"

# the cases are < 35 by construction and the background >= 100 - check it held
assert df.loc[df.near_binder, "tcrdist_min"].max() < 35
assert df.loc[~df.near_binder, "tcrdist_min"].min() >= 100
print("tcrdist to nearest screen-positive binder:")
print(df.groupby("near_binder")["tcrdist_min"]
        .agg(["count", "min", "median", "max"]).round(1))

#%%CODE
df.to_csv("dt_out/atlas_sarscov2/atlas_case_vs_background_predictions.csv", index=None)

#%%MD
The screen's own score distributions, as the reference scale for each epitope

#%%CODE
screen = pd.read_csv(SCREEN, sep="\t")
ref = (screen[screen.ambiguous == 0]
       .assign(label=lambda d: np.where(d.pos == 1, "binder", "non-binder"))
       .groupby(["peptide", "label"])["prediction"].median().unstack())
ref = ref.loc[["TTDPSFLGRY", "YLQPRTFLL"]]
ref

#%%MD
Score distributions

#%%CODE
from scipy.stats import ttest_ind as _tt

# Illustrator-editable: TrueType text (set globally above), all marks vector, no
# rasterisation, no grid, spines despined rather than painted over.
ORDER = [False, True]
LABELS = {True: "TCRvdb evidence", False: "no evidence"}

fig, ax = plt.subplots(figsize=(3.2, 4.2))

sns.boxplot(data=df, x="near_binder", y="prediction", order=ORDER, ax=ax,
            width=0.5, showfliers=False, zorder=3,
            boxprops=dict(facecolor="none", edgecolor="black", linewidth=1.1),
            medianprops=dict(color="black", linewidth=1.8),
            whiskerprops=dict(color="black", linewidth=1.1),
            capprops=dict(color="black", linewidth=1.1))

sns.stripplot(data=df, x="near_binder", y="prediction", order=ORDER, ax=ax,
              size=2.6, alpha=0.55, jitter=0.26, linewidth=0, zorder=2,
              palette={False: "#9BA7B4", True: "#C4694F"}, hue="near_binder",
              hue_order=ORDER, legend=False, rasterized=False)

# significance bracket - two-sided Welch t-test (unequal variances: the two
# groups differ in SD, and Welch does not assume they match)
a = df.loc[df.near_binder, "prediction"]
b = df.loc[~df.near_binder, "prediction"]
_, pv = _tt(a, b, equal_var=False)
stars = "***" if pv < 1e-3 else "**" if pv < 1e-2 else "*" if pv < 0.05 else "n.s."

y0 = df.prediction.max()
h = 0.025
ax.plot([0, 0, 1, 1], [y0 + h, y0 + 2 * h, y0 + 2 * h, y0 + h],
        color="black", linewidth=1.1, solid_capstyle="butt", zorder=4)
ax.text(0.5, y0 + 2.1 * h, stars, ha="center", va="bottom", fontsize=11)
ax.set_ylim(top=y0 + 6 * h)

ax.set_xticks(range(len(ORDER)))
ax.set_xticklabels([LABELS[o] for o in ORDER])
ax.set_xlabel("")
ax.set_ylabel("prediction")
ax.grid(False)
sns.despine(ax=ax, trim=False)

plt.tight_layout()
plt.savefig("figures/boxplot_atlas_case_vs_background.pdf", format="pdf")
plt.show()

print(f"Welch t-test (two-sided): t p = {pv:.3e}  -> {stars}")
print(f"n = {len(a)} with evidence (mean {a.mean():.3f}), "
      f"{len(b)} without (mean {b.mean():.3f})")

#%%CODE
plt.figure(figsize=(4.5, 4))
sns.violinplot(data=df, x="epitope", y="prediction", hue="near_binder",
               hue_order=[False, True], cut=0, split=True, inner="quartile")
for ep, x in [("TTDPSFLGRY", 0), ("YLQPRTFLL", 1)]:
    plt.hlines(ref.loc[ep, "binder"], x - 0.4, x + 0.4,
               color="black", linestyle="--", linewidth=1)
    plt.hlines(ref.loc[ep, "non-binder"], x - 0.4, x + 0.4,
               color="grey", linestyle=":", linewidth=1)
plt.ylabel("prediction")
plt.title("dashed = screen binder median, dotted = non-binder median", fontsize=8)
plt.tight_layout()
plt.savefig("figures/violinplot_atlas_case_vs_background_byEpitope.pdf", format="pdf")
plt.show()

#%%CODE
plt.figure(figsize=(4.5, 4))
sns.stripplot(data=df, x="epitope", y="prediction", hue="near_binder",
              hue_order=[False, True], dodge=True, size=3, alpha=0.6)
plt.tight_layout()
plt.savefig("figures/stripplot_atlas_case_vs_background_byEpitope.pdf", format="pdf")
plt.show()

#%%MD
Significance - two-sided Welch t-test, pooled and per epitope, FDR-BH across the
three tests.

Welch rather than Student because the two groups' SDs differ (e.g. on the YLQ arm,
0.084 for cases vs 0.048 for background). The pooled row mixes two epitopes whose
score scales differ by ~0.2, so its distribution is bimodal and the pooled t-test
is the least trustworthy of the three - read the per-epitope rows.

#%%CODE
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests

tests, pvals = [], []
for name, d in [("pooled", df)] + [(ep, df[df.epitope == ep]) for ep in ["TTDPSFLGRY", "YLQPRTFLL"]]:
    a = d[d.near_binder]["prediction"]
    b = d[~d.near_binder]["prediction"]
    t, pv = ttest_ind(a, b, equal_var=False)
    tests.append((name, len(a), len(b), a.mean(), b.mean(), a.mean() - b.mean(), t, pv))
    pvals.append(pv)

rej, padj, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
tt = pd.DataFrame(tests, columns=["set", "n_case", "n_bg", "mean_case", "mean_bg",
                                  "diff", "t", "p"])
tt["p_adj"] = padj
tt["significant"] = rej
tt.round(4)

#%%MD
AUC - can the score rank a near-binder above a COVID-matched background TCR?

#%%CODE
rows = []
for name, d in [("pooled", df)] + [(ep, df[df.epitope == ep]) for ep in ["TTDPSFLGRY", "YLQPRTFLL"]]:
    y = d.near_binder.astype(int).values
    s = d.prediction.values
    lo, hi = boot_ci(y, s)
    rows.append((name, len(d), int(y.sum()), roc_auc_score(y, s), lo, hi))

auc_tab = pd.DataFrame(rows, columns=["set", "n", "n_case", "AUC", "lo95", "hi95"])
auc_tab.round(3)

#%%CODE
plt.figure(figsize=(4, 4))
for name, d in [("pooled", df)] + [(ep, df[df.epitope == ep]) for ep in ["TTDPSFLGRY", "YLQPRTFLL"]]:
    y = d.near_binder.astype(int).values
    fpr, tpr, _ = roc_curve(y, d.prediction.values)
    a = roc_auc_score(y, d.prediction.values)
    plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC {a:.3f})")
plt.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
plt.xlabel("false positive rate")
plt.ylabel("true positive rate")
plt.legend(fontsize=8, frameon=False)
plt.tight_layout()
plt.savefig("figures/roc_atlas_case_vs_background.pdf", format="pdf")
plt.show()

#%%MD
Does any single raw AF2 feature separate the two sets better than the model?

#%%CODE
cands = ["pmhc_tcr_pae", "model_2_ptm_ft4_pae_0_2", "model_2_ptm_ft4_pae_0_3",
         "model_2_ptm_ft4_plddt", "model_2_ptm_ft4_plddt_1",
         "model_2_ptm_ft4_plddt_2", "model_2_ptm_ft4_plddt_3"]

rows = [("model (ensemble)", roc_auc_score(df.near_binder.astype(int), df.prediction))]
for c in cands:
    # PAE is an error measure, so a binder should have a LOWER value - negate it
    s = -df[c] if "pae" in c else df[c]
    rows.append((c, roc_auc_score(df.near_binder.astype(int), s)))

feat_tab = (pd.DataFrame(rows, columns=["score", "AUC_pooled"])
            .sort_values("AUC_pooled", ascending=False).reset_index(drop=True))
feat_tab.round(3)

#%%MD
## Confound check - the cases are germline-stereotyped, and that is what plddt sees

Every raw AF2 feature beats the model above, and `model_2_ptm_ft4_plddt` reaches 0.853
pooled. A single structural-confidence number should not out-rank a 23-feature model
trained for this job, so the separation is probably not binding.

The cause is in the selection rule. Paired TCRdist < 35 can only be satisfied by TCRs
that share germline V genes and CDR3 length with the binder they matched, so the cases
are a narrow stereotyped family while the background, drawn from >= 100 away, is
germline-diverse. AF2 plddt rises for short, germline-like CDR3 loops. The cells below
quantify both halves of that.

#%%CODE
df["len_a"] = df.cdr3a.str.len()
df["len_b"] = df.cdr3b.str.len()

print("CDR3 length, cases vs background:")
print(df.groupby("near_binder")[["len_a", "len_b"]].agg(["mean", "std"]).round(2))
print()
y = df.near_binder.astype(int)
for c in ["len_a", "len_b"]:
    a = max(roc_auc_score(y, df[c]), roc_auc_score(y, -df[c]))
    print(f"  AUC from {c} ALONE: {a:.3f}")

#%%CODE
for col in ["va", "vb"]:
    for g, lab in [(True, "case"), (False, "background")]:
        s = df[df.near_binder == g][col].value_counts(normalize=True)
        print(f"{col} {lab:11s}: {df[df.near_binder == g][col].nunique():3d} distinct, "
              f"top-3 = {s.head(3).sum()*100:3.0f}%  {list(s.head(3).index)}")

#%%CODE
# plddt alone, per epitope, against the model
rows = []
for ep in ["TTDPSFLGRY", "YLQPRTFLL"]:
    d = df[df.epitope == ep]
    yy = d.near_binder.astype(int)
    rows.append((ep, roc_auc_score(yy, d.model_2_ptm_ft4_plddt),
                 roc_auc_score(yy, d.prediction)))
conf = pd.DataFrame(rows, columns=["epitope", "AUC_plddt_alone", "AUC_model"])
conf.round(3)

#%%MD
**Read the AUCs above as an upper bound, not an estimate of binding detection.**
plddt alone reaches 0.976 on the YLQ arm - near-perfect separation that no binding
signal could explain, since plddt never sees the epitope. The cases are simply shorter
and more germline-stereotyped than the background.

The model (0.646 pooled) is *less* confounded than raw plddt (0.853), which is mildly
reassuring about the model, but the case/background design cannot separate binding from
stereotypy: the selection criterion and the features are both sequence-driven.

The control this needs is a background matched on **V gene and CDR3 length** to the
cases while still being far in CDR3 sequence - i.e. same germline family, different
loop. That is a different background set, not a reanalysis of this one.

#%%MD
## Cohort confound - the YLQ cases are mostly NOT from COVID patients

The background was built to be COVID-enriched (>= 2 COVID donors, >= 80% COVID cells).
Whether that MATCHES the cases was never checked when the set was designed. It does on
one arm and not the other:

| arm | set | COVID-19 cells | EBV_VZV cells |
|---|---|---|---|
| TTD | background | 99.5% | 0.0% |
| TTD | case       | 98.0% | 1.0% |
| YLQ | background | 99.7% | 0.0% |
| YLQ | case       | **41.7%** | **58.3%** |

On the TTD arm cases and background are well matched on cohort. On the YLQ arm they are
not: the YLQ cases are majority EBV_VZV-cohort cells, the YLQ background is essentially
pure COVID cohort. So the YLQ contrast partly compares *studies* rather than TCRs -
different cohorts mean different donors, sample processing and V/J calling.

Under the strict definition (every cell of the clonotype from a COVID-19 donor):

- all 117: 93 COVID-restricted (79.5%)
- TTD:     76 / 80 (95.0%)
- YLQ:     17 / 37 (45.9%), and **20 of 37 are never seen in a COVID donor at all**

Only 1 of the 117 appears in a healthy donor; the 117 span 41 donors in total.

**This inverts the earlier reading of the two arms.** The YLQ arm has the higher AUC
(0.845 vs 0.643) and no COVID-*enrichment* to explain away, so it looked like the clean
comparison. But the absence of COVID enrichment in the YLQ cases is itself the problem
once the background was deliberately made COVID-enriched: the mismatch is the confound.
The YLQ arm therefore carries BOTH the germline-stereotypy confound (plddt alone = 0.976)
and a cohort confound. Neither arm supports a clean binding claim; the stronger-looking
arm is the more confounded one.

#%%CODE
# cell-level cohort composition of the two sets, per arm - recomputed from the atlas
SC_DIR = ("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/"
          "-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/"
          "0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
AKEY = ["vj_v", "vj_j", "vj_aa", "vdj_v", "vdj_j", "vdj_aa"]
_ren = {"va": "vj_v", "ja": "vj_j", "cdr3a": "vj_aa",
        "vb": "vdj_v", "jb": "vdj_j", "cdr3b": "vdj_aa"}

try:
    _cells = pd.read_parquet(f"{SC_DIR}/atlas_cells.parquet")
    _k = df[["va", "ja", "cdr3a", "vb", "jb", "cdr3b", "epitope", "near_binder"]].rename(columns=_ren)
    _h = _cells.merge(_k, on=AKEY, how="inner")
    _ct = pd.crosstab([_h.epitope, _h.near_binder], _h.disease, normalize="index") * 100
    display(_ct.loc[:, _ct.sum() > 0.5].round(1))
    print("\ncells behind each row:")
    print(_h.groupby(["epitope", "near_binder"]).size().to_string())
except FileNotFoundError:
    print("atlas_cells.parquet not available (scratchpad cleared); "
          "see the table in the markdown above")

#%%MD
## The two arms are not comparable to each other - epitope, HLA and length move together

The two arms differ in three ways at once:

| arm | epitope | HLA | peptide length |
|---|---|---|---|
| TTD | TTDPSFLGRY | A\*01:01 | 10-mer |
| YLQ | YLQPRTFLL  | A\*02:01 |  9-mer |

So the gap between the arms' AUCs (0.643 vs 0.845) **cannot be attributed to the
epitope**: epitope identity, HLA allele and peptide length are perfectly collinear
here, and AF2 models a 9-mer in A\*02:01 far more confidently than a 10-mer in
A\*01:01 (see `plddt_1`, the peptide chain, below).

What this does **not** damage: HLA is constant *within* each arm - every TTD row is
A\*01:01 and every YLQ row is A\*02:01, cases and background alike. The case/background
t-tests and AUCs reported per epitope are therefore clean with respect to HLA and
length. Only the between-arm comparison is confounded.

#%%CODE
print("HLA and peptide length within each arm:")
print(df.groupby("epitope").agg(
    n=("prediction", "size"),
    hla=("mhc", lambda s: sorted(s.unique())),
    pep_len=("peptide", lambda s: sorted({len(x) for x in s})),
    both_sets=("near_binder", lambda s: sorted(s.unique())),
).to_string())
print()
# peptide-chain confidence: the structural cost of a 10-mer in A*01:01
print("peptide-chain plddt (chain 1) - the length/HLA effect, independent of the TCR:")
print(df.groupby(["epitope", "near_binder"])["model_2_ptm_ft4_plddt_1"]
        .agg(["mean", "std"]).round(2).to_string())

#%%MD
Within the cases, does the score track how close the TCR is to the known binder?

#%%CODE
from scipy import stats

case_only = df[df.near_binder].copy()
for ep in ["TTDPSFLGRY", "YLQPRTFLL"]:
    d = case_only[case_only.epitope == ep]
    r = stats.spearmanr(d.tcrdist_min, d.prediction)
    print(f"{ep}: Spearman rho={r.statistic:+.3f}  p={r.pvalue:.3f}  (n={len(d)})")

#%%CODE
plt.figure(figsize=(4.5, 4))
sns.regplot(data=case_only[case_only.epitope == "TTDPSFLGRY"],
            x="tcrdist_min", y="prediction", label="TTDPSFLGRY", scatter_kws={"s": 12})
sns.regplot(data=case_only[case_only.epitope == "YLQPRTFLL"],
            x="tcrdist_min", y="prediction", label="YLQPRTFLL", scatter_kws={"s": 12})
plt.xlabel("paired TCRdist to the nearest screen-positive binder")
plt.legend(fontsize=8, frameon=False)
plt.tight_layout()
plt.savefig("figures/regplot_atlas_tcrdist_vs_prediction.pdf", format="pdf")
plt.show()

#%%MD
COVID-donor exposure of the two sets - the thing the background was built to equalise

#%%CODE
cov = df.groupby(["epitope", "near_binder"]).agg(
    n=("prediction", "size"),
    median_cells=("n_cells", "median"),
    median_donors=("n_donors", "median"),
)
cov
'''

cells, kind, buf = [], None, []


def flush():
    if kind is None:
        return
    src = "\n".join(buf).strip("\n")
    if not src:
        return
    if kind == "MD":
        cells.append({"cell_type": "markdown", "metadata": {},
                      "source": src.splitlines(keepends=True)})
    else:
        cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                      "outputs": [], "source": src.splitlines(keepends=True)})


for line in RAW.splitlines():
    if line.strip() in ("#%%MD", "#%%CODE"):
        flush()
        kind = line.strip()[3:]
        buf = []
    else:
        buf.append(line)
flush()

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "cell2tcr", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/"
           "2_5_atlas_case_vs_background.ipynb")
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out} with {len(cells)} cells "
      f"({sum(c['cell_type']=='code' for c in cells)} code, "
      f"{sum(c['cell_type']=='markdown' for c in cells)} markdown)")
