#!/usr/bin/env python3
import json
from pathlib import Path

RAW = r'''
#%%MD
# Atlas TCRs vs a peptide background on their own HLA - scored with **res_af2_v4_allimmrep**

Replaces `2_5_atlas_case_vs_background.ipynb` (now in `previous_scripts/`), which
compared the 117 TCRdist-near TCRs against 500 *other* TCRs. That design was
confounded twice over and could not be rescued by reanalysis:

- **germline stereotypy** - paired TCRdist < 35 forces the cases to share V genes and
  CDR3 length with the binder they matched. `model_2_ptm_ft4_plddt` *alone* separated
  the two TCR sets at AUC 0.976 on the YLQ arm, from a feature that never sees the
  epitope.
- **cohort mismatch** - on the YLQ arm the cases were 58% EBV_VZV-cohort cells while
  the background was 99.7% COVID.

**This design holds the TCR fixed and varies the peptide.** Every TCR appears in both
conditions, so germline usage, CDR3 length, source cohort, clonal abundance and motif
membership are controlled *within* each TCR by construction. Neither confound above
can arise.

| arm | TCRs | HLA | background peptides | complexes |
|---|---|---|---|---|
| TTD | 80 | A\*01:01 |  44 | 3,520 |
| YLQ | 37 | A\*02:01 | 142 | 5,254 |

Background peptides are every SARS-CoV-2 peptide for that HLA with netMHCpan-4.1
**Aff_nM < 50** (`2_3`'s netMHCpan rerun, `dt_out/sars_cov2_analysis/netmhcpan41_sarscov2_ranks.tsv`).
The cognate epitope is itself in each pool (TTDPSFLGRY 5.77 nM, YLQPRTFLL 4.30 nM) and
is folded here rather than carried over, so there is one output directory and no
cross-run join.

The question is now **within-TCR and paired**: does a TCR score higher against its
cognate epitope than against other strong binders presented on the same HLA? Every
test below is therefore paired, not two-sample.

Built by `../tcrdock/prepare_atlas_peptide_background.py`; folded by
`../tcrdock/atlas_peptide_background_batched/` (12 jobs, SL2 teichlab).

#%%MD
Collation, run once the folding jobs finish:

```
cd ../tcrdock
python - <<'EOF'
from pathlib import Path
import pandas as pd
R = Path("dt_out/atlas_peptide_background")
f = sorted(R.glob("*/pred_*_final.tsv"))
pd.concat([pd.read_csv(x, sep="\t") for x in f], ignore_index=True, sort=False) \
  .to_csv(R / "collated_results.tsv", sep="\t", index=False)
print(len(f))
EOF
python $TCRDOCK/add_pmhc_tcr_pae_to_tsvfile.py \
  --infile  dt_out/atlas_peptide_background/collated_results.tsv \
  --outfile dt_out/atlas_peptide_background/collated_results_w_pae.tsv --clobber
```

#%%CODE
from pathlib import Path
import joblib
import json
import numpy as np
import pandas as pd

from scipy import stats
from sklearn.metrics import roc_auc_score

import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

matplotlib.rcParams["pdf.fonttype"] = 42   # TrueType, Illustrator-editable
matplotlib.rcParams["ps.fonttype"] = 42
sns.set_style("white")                     # no grid
Path("figures").mkdir(exist_ok=True)
Path("dt_out/atlas_peptide_background").mkdir(parents=True, exist_ok=True)

FOLD_FILE  = "../tcrdock/dt_out/atlas_peptide_background/collated_results_w_pae.tsv"
RANK_FILE  = "dt_out/sars_cov2_analysis/netmhcpan41_sarscov2_ranks.tsv"
TRAIN_FILE = "dt/training_pool.tsv"
MODEL      = "dt_out/res_af2_v4_allimmrep"

RNG = np.random.default_rng(0)


def load_rf_ensemble(prefix: str):
    # load_rf_ensemble()
    prefix = Path(prefix)
    models = joblib.load(prefix.with_suffix(".joblib"))
    features = json.loads(prefix.with_suffix(".meta.json").read_text())["features"]
    return models, features


def predict_with_ensemble(ensemble, features, df_new):
    models = ensemble[0] if isinstance(ensemble, tuple) else ensemble
    probas = np.vstack([m.predict_proba(df_new[features])[:, 1] for m in models])
    return probas.mean(axis=0), probas


def stars(p):
    return "***" if p < 1e-3 else "**" if p < 1e-2 else "*" if p < 0.05 else "n.s."

#%%CODE
model = load_rf_ensemble(prefix=MODEL)
features = model[1]   # take the feature list from the model's meta.json
print(f"{len(model[0])} forests, {len(features)} features")

#%%MD
Load and score

#%%CODE
df = pd.read_csv(FOLD_FILE, sep="\t")
print(f"{len(df)} folded complexes")

missing = [f for f in features if f not in df.columns]
assert not missing, f"missing model features: {missing}"
assert df["complex_name"].is_unique

# is_cognate travelled through run_prediction.py from the input TSV
df["is_cognate"] = df["is_cognate"].astype(bool)
print(df.groupby(["arm", "mhc"]).agg(
    complexes=("complex_name", "size"), tcrs=("tcr_name", "nunique"),
    peptides=("peptide", "nunique"), cognate=("is_cognate", "sum")).to_string())

#%%CODE
p, probas = predict_with_ensemble(ensemble=model, features=features, df_new=df)
df["prediction"] = p
df["prediction_sd"] = probas.std(axis=0)
df.to_csv("dt_out/atlas_peptide_background/atlas_peptide_background_predictions.csv",
          index=None)

#%%CODE
df.groupby(["arm", "is_cognate"])["prediction"].agg(["count", "mean", "median", "std"]).round(3)

#%%MD
## Per-TCR: where does the cognate epitope sit in that TCR's own peptide panel?

This is the whole point of the design - each TCR is its own control.

#%%CODE
rows = []
for (arm, tcr), g in df.groupby(["arm", "tcr_name"]):
    cog = g[g.is_cognate]
    bg = g[~g.is_cognate]
    assert len(cog) == 1, f"{tcr}: {len(cog)} cognate rows"
    c = cog.prediction.iloc[0]
    rows.append({
        "arm": arm, "tcr_name": tcr,
        "cognate_score": c,
        "bg_mean": bg.prediction.mean(),
        "bg_sd": bg.prediction.std(),
        "n_bg": len(bg),
        "diff": c - bg.prediction.mean(),
        "z": (c - bg.prediction.mean()) / bg.prediction.std(),
        "pct_bg_below": (bg.prediction < c).mean() * 100,
        "rank_of_cognate": int((bg.prediction >= c).sum()) + 1,   # 1 = best in panel
    })
per_tcr = pd.DataFrame(rows)
per_tcr.to_csv("dt_out/atlas_peptide_background/per_tcr_cognate_vs_background.csv", index=None)
print(f"{len(per_tcr)} TCRs")
per_tcr.groupby("arm")[["cognate_score", "bg_mean", "diff", "z", "pct_bg_below"]].mean().round(3)

#%%CODE
# how often is the cognate the top-scoring peptide for its own TCR?
for arm, g in per_tcr.groupby("arm"):
    n = len(g)
    print(f"{arm}  (n={n} TCRs, {int(g.n_bg.iloc[0])} background peptides each)")
    print(f"   cognate ranked #1 of its panel : {(g.rank_of_cognate == 1).sum():3d} "
          f"({(g.rank_of_cognate == 1).mean()*100:5.1f}%)   [chance {100/(g.n_bg.iloc[0]+1):.1f}%]")
    for k in (3, 5, 10):
        print(f"   cognate in the top {k:2d}          : {(g.rank_of_cognate <= k).sum():3d} "
              f"({(g.rank_of_cognate <= k).mean()*100:5.1f}%)   "
              f"[chance {k*100/(g.n_bg.iloc[0]+1):.1f}%]")
    print(f"   cognate above its panel mean   : {(g['diff'] > 0).sum():3d} "
          f"({(g['diff'] > 0).mean()*100:5.1f}%)   [chance 50%]")
    print()

#%%MD
Paired two-sided t-test on the per-TCR difference (cognate - own background mean).
Paired, because the same TCR supplies both numbers.

#%%CODE
rows, pvals = [], []
for name, g in [("pooled", per_tcr)] + [(a, d) for a, d in per_tcr.groupby("arm")]:
    t, pv = stats.ttest_1samp(g["diff"], 0.0)          # == paired t-test on the pair
    rows.append((name, len(g), g["diff"].mean(), g["diff"].std(), g.z.mean(), t, pv))
    pvals.append(pv)

from statsmodels.stats.multitest import multipletests
rej, padj, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
tt = pd.DataFrame(rows, columns=["set", "n_tcr", "mean_diff", "sd_diff", "mean_z", "t", "p"])
tt["p_adj"] = padj
tt["sig"] = [stars(x) for x in padj]
tt.round(4)

#%%MD
Figures

#%%CODE
ORDER = ["TTDPSFLGRY", "YLQPRTFLL"]
LBL = {"TTDPSFLGRY": "TTD / A*01:01", "YLQPRTFLL": "YLQ / A*02:01"}

fig, ax = plt.subplots(figsize=(3.4, 4.2))
sns.boxplot(data=per_tcr, x="arm", y="diff", order=ORDER, ax=ax, width=0.5,
            showfliers=False, zorder=3,
            boxprops=dict(facecolor="none", edgecolor="black", linewidth=1.1),
            medianprops=dict(color="black", linewidth=1.8),
            whiskerprops=dict(color="black", linewidth=1.1),
            capprops=dict(color="black", linewidth=1.1))
sns.stripplot(data=per_tcr, x="arm", y="diff", order=ORDER, ax=ax, hue="arm",
              hue_order=ORDER, legend=False, size=3.2, alpha=0.6, jitter=0.25,
              linewidth=0, zorder=2, palette={"TTDPSFLGRY": "#C4694F", "YLQPRTFLL": "#4878A8"})
ax.axhline(0, color="grey", linestyle="--", linewidth=1, zorder=1)

y0 = per_tcr["diff"].max(); h = (per_tcr["diff"].max() - per_tcr["diff"].min()) * 0.05
for i, arm in enumerate(ORDER):
    pv = float(tt.loc[tt.set == arm, "p_adj"].iloc[0])
    ax.text(i, y0 + h, stars(pv), ha="center", va="bottom", fontsize=11)
ax.set_ylim(top=y0 + 5 * h)
ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([LBL[a] for a in ORDER])
ax.set_xlabel(""); ax.set_ylabel("cognate score - own background mean")
ax.grid(False); sns.despine(ax=ax)
plt.tight_layout()
plt.savefig("figures/atlas_peptide_background_paired_diff.pdf", format="pdf")
plt.show()

#%%CODE
# where the cognate falls inside each TCR's own panel
fig, ax = plt.subplots(figsize=(4.2, 4.2))
for arm, c in zip(ORDER, ["#C4694F", "#4878A8"]):
    g = per_tcr[per_tcr.arm == arm]
    ax.hist(g.pct_bg_below, bins=np.arange(0, 105, 5), alpha=0.6, color=c,
            label=f"{LBL[arm]} (n={len(g)})")
ax.axvline(50, color="grey", linestyle="--", linewidth=1)
ax.set_xlabel("% of the TCR's own background peptides scoring below its cognate")
ax.set_ylabel("TCRs")
ax.legend(fontsize=8, frameon=False)
ax.grid(False); sns.despine(ax=ax)
plt.tight_layout()
plt.savefig("figures/atlas_peptide_background_cognate_percentile.pdf", format="pdf")
plt.show()

#%%MD
## Affinity control

Both cognates sit near the top of their pool by predicted affinity (TTD 5.77 nM of a
2.6-49.5 range; YLQ 4.30 nM of 2.0-49.3). If the score tracks predicted pMHC
stability, the cognate would score high for that reason alone. So fit the
score-vs-affinity trend **within the background peptides only**, then ask whether the
cognate sits above its own TCR's fitted trend.

#%%CODE
rank = pd.read_csv(RANK_FILE, sep="\t").rename(columns={"HLA": "mhc", "Peptide": "peptide"})
df = df.merge(rank[["mhc", "peptide", "Rank_EL", "Rank_BA", "Aff_nM", "Identity"]],
              on=["mhc", "peptide"], how="left", suffixes=("", "_r"))
print("rows with no netMHCpan annotation:", df.Aff_nM.isna().sum())

bg_only = df[~df.is_cognate]
for arm, g in bg_only.groupby("arm"):
    r = stats.spearmanr(g.Aff_nM, g.prediction)
    rb = stats.spearmanr(g.Rank_EL, g.prediction)
    print(f"{arm}: within background peptides, Spearman(Aff_nM, score)={r.statistic:+.3f} "
          f"(p={r.pvalue:.1e}); Spearman(Rank_EL, score)={rb.statistic:+.3f}")

#%%CODE
# residual test: per TCR, regress score on log10(Aff_nM) over its background peptides,
# then score the cognate against that TCR's own fitted line
rows = []
for (arm, tcr), g in df.groupby(["arm", "tcr_name"]):
    bg = g[~g.is_cognate].dropna(subset=["Aff_nM"])
    cog = g[g.is_cognate].dropna(subset=["Aff_nM"])
    if len(bg) < 5 or len(cog) != 1:
        continue
    x = np.log10(bg.Aff_nM.values); y = bg.prediction.values
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    xc = np.log10(cog.Aff_nM.iloc[0])
    rc = cog.prediction.iloc[0] - (a + b * xc)
    rows.append({"arm": arm, "tcr_name": tcr, "cognate_resid": rc,
                 "resid_sd": resid.std(),
                 "z_resid": rc / resid.std() if resid.std() > 0 else np.nan,
                 "pct_resid_below": (resid < rc).mean() * 100})
resid_tab = pd.DataFrame(rows)
print(f"{len(resid_tab)} TCRs with a usable fit")

out, pv = [], []
for name, g in [("pooled", resid_tab)] + [(a, d) for a, d in resid_tab.groupby("arm")]:
    t, p = stats.ttest_1samp(g.cognate_resid.dropna(), 0.0)
    out.append((name, len(g), g.cognate_resid.mean(), g.z_resid.mean(), t, p)); pv.append(p)
rej, padj, _, _ = multipletests(pv, alpha=0.05, method="fdr_bh")
rt = pd.DataFrame(out, columns=["set", "n_tcr", "mean_resid", "mean_z", "t", "p"])
rt["p_adj"] = padj; rt["sig"] = [stars(x) for x in padj]
rt.round(4)

#%%CODE
fig, axes = plt.subplots(1, 2, figsize=(8, 4), sharey=True)
for ax, arm, c in zip(axes, ORDER, ["#C4694F", "#4878A8"]):
    g = df[df.arm == arm]
    ax.scatter(g.loc[~g.is_cognate, "Aff_nM"], g.loc[~g.is_cognate, "prediction"],
               s=4, alpha=0.25, color="#9BA7B4", label="background peptides",
               rasterized=False)
    ax.scatter(g.loc[g.is_cognate, "Aff_nM"], g.loc[g.is_cognate, "prediction"],
               s=22, color=c, edgecolor="black", linewidth=0.5, zorder=3,
               label="cognate epitope")
    ax.set_xscale("log")
    ax.set_xlabel("netMHCpan Aff (nM)"); ax.set_title(LBL[arm], fontsize=10)
    ax.grid(False); sns.despine(ax=ax)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
axes[0].set_ylabel("prediction")
plt.tight_layout()
plt.savefig("figures/atlas_peptide_background_score_vs_affinity.pdf", format="pdf")
plt.show()

#%%MD
## Which peptides does the model like, independent of the TCR?

A peptide-level effect that is shared across all TCRs is a pMHC artefact, not
specificity. If the cognate only stands out because its *peptide* scores high for
everyone, that is not TCR recognition.

#%%CODE
pep = (df.groupby(["arm", "peptide", "is_cognate"])
         .prediction.agg(["mean", "std", "size"]).reset_index()
         .sort_values(["arm", "mean"], ascending=[True, False]))
for arm in ORDER:
    g = pep[pep.arm == arm].reset_index(drop=True)
    pos = g.index[g.is_cognate][0] + 1
    print(f"{arm}: cognate peptide ranks {pos} of {len(g)} by mean score across all TCRs")
    print(g.head(6)[["peptide", "is_cognate", "mean", "std"]].round(3).to_string(index=False))
    print()

#%%MD
## Is any background peptide in the model's training data?

TTDPSFLGRY is in training as 49 all-positive rows (see `0_0_prepare_datasets.ipynb`),
so its arm's cognate score is partly memorised. YLQPRTFLL was removed from training in
full. Check the background peptides too.

#%%CODE
train = pd.read_csv(TRAIN_FILE, sep="\t", low_memory=False)
tp = set(train.peptide.unique())
seen = df.assign(in_train=df.peptide.isin(tp))
print(f"training pool: {len(tp)} distinct peptides")
print()
print(seen.groupby(["arm", "is_cognate"]).in_train.agg(["size", "sum", "mean"]).round(3).to_string())
print()
ov = sorted(set(df.peptide.unique()) & tp)
print(f"folded peptides that are also in training ({len(ov)}): {ov}")

#%%CODE
# do the training-seen peptides score differently? (a memorisation check)
for arm, g in seen.groupby("arm"):
    a = g[g.in_train & ~g.is_cognate].prediction
    b = g[~g.in_train & ~g.is_cognate].prediction
    if len(a) > 2 and len(b) > 2:
        t, pv = stats.ttest_ind(a, b, equal_var=False)
        print(f"{arm}: background peptides in training (n={len(a)}, mean {a.mean():.3f}) "
              f"vs not (n={len(b)}, mean {b.mean():.3f})  t={t:.2f} p={pv:.2e}")
    else:
        print(f"{arm}: too few training-seen background peptides to test (n={len(a)})")

#%%MD
## Raw-feature benchmark

In `2_5` every raw AF2 feature beat the model, which is what exposed the stereotypy
confound. Repeat it here. Within this design a raw feature CAN still win legitimately,
but `plddt`-type features should now be far weaker, because the TCR is held fixed and
only the peptide changes.

#%%CODE
cands = ["pmhc_tcr_pae", "model_2_ptm_ft4_pae_0_2", "model_2_ptm_ft4_pae_0_3",
         "model_2_ptm_ft4_plddt", "model_2_ptm_ft4_plddt_1",
         "model_2_ptm_ft4_plddt_2", "model_2_ptm_ft4_plddt_3"]

rows = []
for arm, g in df.groupby("arm"):
    y = g.is_cognate.astype(int)
    rows.append((arm, "model (ensemble)", roc_auc_score(y, g.prediction)))
    for c in cands:
        s = -g[c] if "pae" in c else g[c]
        rows.append((arm, c, roc_auc_score(y, s)))
feat = (pd.DataFrame(rows, columns=["arm", "score", "AUC"])
        .pivot(index="score", columns="arm", values="AUC")
        .sort_values(ORDER[0], ascending=False))
feat.round(3)

#%%MD
Note on the AUCs above: the classes are hugely imbalanced (1 cognate vs 44 or 141
background peptides per TCR), so AUC here answers "can the score rank the cognate above
background complexes" pooled over TCRs. The per-TCR paired statistics earlier are the
primary result; this table is for comparing scores against each other, not for an
absolute claim.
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

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "cell2tcr", "language": "python",
                                  "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

out = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/"
           "2_3_atlas_peptide_background.ipynb")
out.write_text(json.dumps(nb, indent=1))
print(f"wrote {out.name}: {len(cells)} cells "
      f"({sum(c['cell_type']=='code' for c in cells)} code, "
      f"{sum(c['cell_type']=='markdown' for c in cells)} markdown)")
