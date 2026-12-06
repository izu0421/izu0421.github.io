import json
from pathlib import Path
def C(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n")}
def M(s): return {"cell_type":"markdown","metadata":{},"source":s.strip("\n")}

cells=[
M("""
# 1_0 — Is `pmhc_tcr_pae` alone as good as the full AF2 feature set?

`pmhc_tcr_pae` is a single number: the mean predicted aligned error over every pMHC–TCR
residue pair. The other 22 AF2 features are the components it is built from — the overall
pLDDT/PAE and the per-chain pLDDT and chain-pair PAE blocks. So the question is whether
the summary already carries what the model needs, or whether the components add something.

| set | features |
|---|---|
| **A** | `pmhc_tcr_pae` alone (1) |
| **B** | the 22 component AF2 features, **without** `pmhc_tcr_pae` |
| **C** | all 23 (what the deployed model uses) |

Run on the **full training pool** from `0_0_prepare_datasets.ipynb` — 15,538 rows across
60 peptides — not the smaller bond-joined subset that `1_1` uses, so these numbers are on
the same data the deployed model is trained on.

Every run draws one stratified 80/20 split and fits all three sets **on that same split**,
so the AUCs are paired run by run and differences are not split noise.

**Two AUCs are reported.** Pooled, and computed within each peptide then averaged. They
differ by ~0.2 here: the pool's 60 peptides have binder rates from 0.007 to 1.00 and most
AF2 features are largely determined by peptide identity, so a pooled AUC partly rewards
recognising *which* peptide a row is. **Quote the within-peptide number.**
"""),
C('''
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import combinations
from scipy.stats import wilcoxon
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

sns.set_context("notebook"); sns.set_style("whitegrid")
matplotlib.rcParams["pdf.fonttype"] = 42      # Illustrator-friendly: editable text
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "none"
Path("figures").mkdir(exist_ok=True)

N_RUNS, TEST_SIZE = 50, 0.2
RF_PARAMS = dict(n_estimators=500, max_depth=None, class_weight="balanced", n_jobs=-1)

def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "ns"
'''),
M("## 1. The full training pool"),
C('''
df = pd.read_csv("dt/training_pool.tsv", sep="\\t")
print(f"pool: {len(df):,} rows, {df.peptide.nunique()} peptides, "
      f"binder rate {df.positive.mean():.3f}")
print("by source:", df.source.value_counts().to_dict())

per_pep = df.groupby("peptide").agg(n=("positive", "size"), binder_rate=("positive", "mean"))
print(f"\\nbinder rate across peptides: {per_pep.binder_rate.min():.3f} - "
      f"{per_pep.binder_rate.max():.3f}   <- why the pooled AUC is inflated")
per_pep.round(3).sort_values("n", ascending=False).head(10)
'''),
C('''
PAE_ONLY = ["pmhc_tcr_pae"]

# the 22 components, deliberately excluding pmhc_tcr_pae
AF2_COMPONENTS = [
    "model_2_ptm_ft4_plddt", "model_2_ptm_ft4_pae",
    "model_2_ptm_ft4_plddt_0", "model_2_ptm_ft4_pae_0_0", "model_2_ptm_ft4_pae_0_1",
    "model_2_ptm_ft4_pae_0_2", "model_2_ptm_ft4_pae_0_3",
    "model_2_ptm_ft4_plddt_1", "model_2_ptm_ft4_pae_1_0", "model_2_ptm_ft4_pae_1_1",
    "model_2_ptm_ft4_pae_1_2", "model_2_ptm_ft4_pae_1_3",
    "model_2_ptm_ft4_plddt_2", "model_2_ptm_ft4_pae_2_0", "model_2_ptm_ft4_pae_2_1",
    "model_2_ptm_ft4_pae_2_2", "model_2_ptm_ft4_pae_2_3",
    "model_2_ptm_ft4_plddt_3", "model_2_ptm_ft4_pae_3_0", "model_2_ptm_ft4_pae_3_1",
    "model_2_ptm_ft4_pae_3_2", "model_2_ptm_ft4_pae_3_3",
]

FEATURE_SETS = {
    "A: pmhc_tcr_pae only":   PAE_ONLY,
    "B: 22 AF2 components":   AF2_COMPONENTS,
    "C: all 23":              PAE_ONLY + AF2_COMPONENTS,
}
for k, v in FEATURE_SETS.items():
    print(f"{k:24s} {len(v):2d} features")
missing = [f for f in PAE_ONLY + AF2_COMPONENTS if f not in df.columns]
assert not missing, f"absent from the pool: {missing}"
assert df[PAE_ONLY + AF2_COMPONENTS].isna().sum().sum() == 0, "NaN in features"
'''),
M("## 2. 50 paired splits"),
C('''
def within_peptide_auc(frame, min_n=20):
    a = [roc_auc_score(g.positive, g.p) for _, g in frame.groupby("peptide")
         if g.positive.nunique() == 2 and len(g) >= min_n]
    return float(np.mean(a)) if a else np.nan

rows = []
for run in range(N_RUNS):
    tr_i, te_i = train_test_split(np.arange(len(df)), test_size=TEST_SIZE,
                                  random_state=run, stratify=df["positive"])
    tr, te = df.iloc[tr_i], df.iloc[te_i]
    for name, feats in FEATURE_SETS.items():
        rf = RandomForestClassifier(random_state=run, **RF_PARAMS).fit(tr[feats], tr["positive"])
        d = te.assign(p=rf.predict_proba(te[feats])[:, 1])
        rows.append({"run": run, "feature_set": name,
                     "auc_pooled": roc_auc_score(d.positive, d.p),
                     "auc_within_peptide": within_peptide_auc(d)})
res = pd.DataFrame(rows)
print(f"{N_RUNS} runs x {len(FEATURE_SETS)} feature sets = {len(res)} fits\\n")
res.groupby("feature_set")[["auc_pooled", "auc_within_peptide"]].agg(
    ["mean", "std", "min", "max"]).round(3)
'''),
M("""
## 3. Statistics

Paired Wilcoxon signed-rank across the 50 runs (splits are shared, so pairing is 1:1),
Benjamini–Hochberg corrected over the three comparisons, for both metrics.
"""),
C('''
order = list(FEATURE_SETS)

def paired_tests(metric):
    wide = res.pivot(index="run", columns="feature_set", values=metric)[order]
    out = []
    for a, b in combinations(order, 2):
        diff = wide[a] - wide[b]
        stat, p = wilcoxon(diff)
        out.append({"metric": metric, "set_1": a, "set_2": b,
                    "median_diff": diff.median(), "wins_1": int((diff > 0).sum()),
                    "n": len(diff), "p_value": p})
    out = pd.DataFrame(out)
    out["p_fdr_bh"] = multipletests(out["p_value"], method="fdr_bh")[1]
    out["sig"] = out["p_fdr_bh"].apply(stars)
    return out

stats_all = pd.concat([paired_tests("auc_pooled"),
                       paired_tests("auc_within_peptide")], ignore_index=True)
display(stats_all.round(4))

print("median difference, set_1 minus set_2 (positive = set_1 better):")
for m in ["auc_pooled", "auc_within_peptide"]:
    print(f"\\n  {m}")
    for _, r in stats_all[stats_all.metric == m].iterrows():
        print(f"    {r.set_1:24s} vs {r.set_2:24s} {r.median_diff:+.4f}  "
              f"{r.sig:3s} (q={r.p_fdr_bh:.3g}, wins {r.wins_1}/{r.n})")
'''),
M("## 4. Plot"),
C('''
palette = {order[0]: "#3B7EA1", order[1]: "#E8A33D", order[2]: "#55A868"}
INK = "#1A1A1A"

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
for ax, metric, ttl in [
        (axes[0], "auc_pooled",         "pooled AUC\\n(inflated by peptide identity)"),
        (axes[1], "auc_within_peptide", "within-peptide AUC\\n(the honest one)")]:
    g = res.groupby("feature_set")[metric].agg(["mean", "std"]).loc[order]
    ax.bar(range(len(order)), g["mean"], yerr=g["std"], capsize=6,
           color=[palette[k] for k in order], edgecolor="black", linewidth=.6,
           error_kw=dict(ecolor="black", lw=1.2))
    for i, k in enumerate(order):
        v = res.loc[res.feature_set == k, metric].values
        ax.scatter(np.random.default_rng(0).normal(i, 0.055, len(v)), v,
                   s=7, color="black", alpha=.45, zorder=3)
    ax.axhline(0.5, color="grey", ls="--", lw=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([o.replace(": ", ":\\n") for o in order], fontsize=8.5, color=INK)
    ax.set_ylabel("ROC-AUC", color=INK); ax.set_title(ttl, fontsize=10, color=INK)

    sub = stats_all[stats_all.metric == metric]
    pos = {m: i for i, m in enumerate(order)}
    base = (g["mean"] + g["std"]).max()
    span = res[metric].max() - res[metric].min()
    for i, (_, r) in enumerate(sub.iterrows()):
        x1, x2 = pos[r.set_1], pos[r.set_2]
        y = base + 0.02 + i * max(span * 0.16, 0.012)
        ax.plot([x1, x1, x2, x2], [y, y + .004, y + .004, y], color="black", lw=1)
        ax.text((x1 + x2) / 2, y + .005, r.sig, ha="center", va="bottom", fontsize=9)

fig.suptitle(f"pmhc_tcr_pae alone vs the AF2 components — mean ± SD over {N_RUNS} paired splits",
             fontsize=11)
plt.tight_layout()
plt.savefig("figures/pae_only_vs_af2_components.pdf", bbox_inches="tight")
plt.show()
'''),
M("""
## Summary

- `res` holds the per-run AUCs, `stats_all` the paired tests.
- Read the **within-peptide** column; the pooled one is shown only to size the
  peptide-identity confound.
- Set C is the feature set the deployed model (`res_af2_v4_allimmrep`) uses, so the
  A-vs-C and B-vs-C rows say what the single summary feature, and the components, each
  contribute to it.
"""),
]
nb={"cells":cells,
    "metadata":{"kernelspec":{"display_name":"cell2tcr","language":"python","name":"cell2tcr"},
                "language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":5}
out="/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/1_0_pae_vs_af2_features.ipynb"
Path(out).write_text(json.dumps(nb, indent=1))
print(f"wrote {out}: {len(cells)} cells")
