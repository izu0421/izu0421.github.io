import json, shutil
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
NB="1_1_analysis_biophys.ipynb"
shutil.copy(NB, f"{SP}/1_1_bypeptide_backup.ipynb")
def C(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n")}
def M(s): return {"cell_type":"markdown","metadata":{},"source":s.strip("\n")}

cells=[
M("""
# Biophysical features: does adding PyRosetta and interface bonds beat `pmhc_tcr_pae`?

Three nested feature sets, each trained as a Random Forest over **50 repeated splits**:

| set | features |
|---|---|
| **A** | `pmhc_tcr_pae` alone (1) |
| **B** | `pmhc_tcr_pae` + PyRosetta interface energetics (7) |
| **C** | `pmhc_tcr_pae` + PyRosetta + interface bond counts (19) |

Each run uses the **same split for all three sets**, so the AUCs are paired run-by-run and
can be compared with a paired test.

### Two AUCs are reported for every run

- **pooled** - AUC over all held-out rows at once.
- **within-peptide** - AUC computed inside each peptide, then averaged.

They answer different questions and here they differ by ~0.2. The BEAM data has only 12
peptides with binder rates from **0.007 (ATIGTAMYK) to 0.786 (AVFDRKSDAK)**, and most
structural features are largely determined by peptide identity, so a pooled AUC partly
rewards recognising *which peptide* a row is. **Quote the within-peptide number**; the
pooled one is kept to show the size of the confound.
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
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
Path("figures").mkdir(exist_ok=True)

N_RUNS   = 50
TEST_SIZE = 0.2
RF_PARAMS = dict(n_estimators=500, class_weight="balanced", n_jobs=-1)

def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "ns"
'''),
M("## 1. Data — BEAM rows with PyRosetta scores and interface bond counts"),
C('''
df = pd.read_csv("dt/combined_df_merged_stats_pyrosetta_BEAM2.csv")
df["positive"] = (df["type"] == "binder").astype(int)
df["peptide"]  = df["peptide"].astype(str)
print(f"BEAM + PyRosetta table: {len(df)} rows")

# interface bonds (9_2_BEAM_bond_counts.py). Rows where STCRpy failed are DROPPED, not
# zero-filled - a zero would read as "no bonds" rather than "not measured".
bonds = pd.read_csv("dt/BEAM_bond_counts.csv")
bond_ok = bonds["error"].isna() | (bonds["error"].astype(str).str.strip() == "")
bond_features = [c for c in bonds.columns if c.startswith("n_")]
bonds = bonds[bond_ok].dropna(subset=["file_name"]).drop_duplicates("file_name")
print(f"bond structures usable: {int(bond_ok.sum())} of {len(bond_ok)} "
      f"({1 - bond_ok.mean():.1%} failed in STCRpy)")

n0 = len(df)
df = df.dropna(subset=["file_name"]).merge(
        bonds[["file_name"] + bond_features], on="file_name", validate="m:1")
print(f"after joining bonds: {n0} -> {len(df)} rows ({len(df)/n0:.1%} kept), "
      f"{df.peptide.nunique()} peptides")

per_pep = df.groupby("peptide").agg(n=("positive", "size"), binder_rate=("positive", "mean"))
print(f"\\nbinder rate by peptide ranges {per_pep.binder_rate.min():.3f} - "
      f"{per_pep.binder_rate.max():.3f}  <- the reason to score within peptide")
per_pep.round(3).sort_values("n", ascending=False)
'''),
C('''
PAE_ONLY   = ["pmhc_tcr_pae"]
PYROSETTA  = [c for c in df.columns if c.startswith("pyrosetta_")]
BONDS      = [c for c in bond_features if c in df.columns and df[c].std() > 0]

FEATURE_SETS = {
    "A: pmhc_tcr_pae":                 PAE_ONLY,
    "B: + pyrosetta":                  PAE_ONLY + PYROSETTA,
    "C: + pyrosetta + bonds":          PAE_ONLY + PYROSETTA + BONDS,
}
for k, v in FEATURE_SETS.items():
    print(f"{k:28s} {len(v):2d} features")
print(f"\\nPyRosetta: {PYROSETTA}")
print(f"Bonds    : {BONDS}")
assert df[PAE_ONLY + PYROSETTA + BONDS].isna().sum().sum() == 0, "NaN in features"
'''),
M("""
## 2. 50 repeated splits

Every run draws one stratified 80/20 split and fits all three feature sets **on that same
split**, so differences between sets are not split noise.
"""),
C('''
def within_peptide_auc(frame, min_n=20):
    a = [roc_auc_score(g.positive, g.p) for _, g in frame.groupby("peptide")
         if g.positive.nunique() == 2 and len(g) >= min_n]
    return float(np.mean(a)) if a else np.nan

rows = []
for run in range(N_RUNS):
    tr_idx, te_idx = train_test_split(
        np.arange(len(df)), test_size=TEST_SIZE, random_state=run,
        stratify=df["positive"])
    tr, te = df.iloc[tr_idx], df.iloc[te_idx]
    for name, feats in FEATURE_SETS.items():
        rf = RandomForestClassifier(random_state=run, **RF_PARAMS).fit(tr[feats], tr["positive"])
        p = rf.predict_proba(te[feats])[:, 1]
        d = te.assign(p=p)
        rows.append({"run": run, "feature_set": name,
                     "auc_pooled": roc_auc_score(d.positive, d.p),
                     "auc_within_peptide": within_peptide_auc(d)})
res = pd.DataFrame(rows)
print(f"{N_RUNS} runs x {len(FEATURE_SETS)} feature sets = {len(res)} fits\\n")

summary = (res.groupby("feature_set")[["auc_pooled", "auc_within_peptide"]]
             .agg(["mean", "std", "min", "max"]).round(3))
display(summary)
'''),
M("""
## 3. Statistics

Paired Wilcoxon signed-rank across the 50 runs (the splits are shared, so the pairing is
1:1), Benjamini-Hochberg corrected over the three comparisons. Run separately for the
pooled and the within-peptide AUC.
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
                    "median_diff": diff.median(), "mean_diff": diff.mean(),
                    "wins_1": int((diff > 0).sum()), "n": len(diff),
                    "wilcoxon": stat, "p_value": p})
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
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
palette = {order[0]: "#4C72B0", order[1]: "#DD8452", order[2]: "#55A868"}

for ax, metric, ttl in [(axes[0], "auc_pooled", "pooled AUC (inflated by peptide identity)"),
                        (axes[1], "auc_within_peptide", "within-peptide AUC (the honest one)")]:
    sns.boxplot(data=res, x="feature_set", y=metric, order=order, palette=palette, ax=ax)
    sns.stripplot(data=res, x="feature_set", y=metric, order=order,
                  color="black", size=2.5, alpha=.5, jitter=True, ax=ax)
    ax.axhline(0.5, color="grey", ls="--", lw=1)
    ax.set_title(f"{ttl}\\n{N_RUNS} repeated splits"); ax.set_xlabel("")
    ax.set_xticklabels([t.get_text().replace(": ", ":\\n") for t in ax.get_xticklabels()],
                       fontsize=8)
    # significance brackets
    sub = stats_all[stats_all.metric == metric]
    pos = {m: i for i, m in enumerate(order)}
    base = res[metric].max() + 0.01
    for i, (_, r) in enumerate(sub.iterrows()):
        x1, x2 = pos[r.set_1], pos[r.set_2]
        y = base + i * (res[metric].max() - res[metric].min()) * 0.12
        ax.plot([x1, x1, x2, x2], [y, y + 0.004, y + 0.004, y], color="black", lw=1)
        ax.text((x1 + x2) / 2, y + 0.005, r.sig, ha="center", va="bottom", fontsize=9)

plt.tight_layout()
plt.savefig("figures/biophys_feature_sets_50runs.pdf", bbox_inches="tight")
plt.show()
'''),
M("""
## Summary

- `summary` - mean/sd AUC per feature set over the 50 runs, pooled and within peptide.
- `stats_all` - paired Wilcoxon between sets, FDR corrected, for both metrics.
- `res` - the raw per-run AUCs if you want to re-plot or test differently.

Read the **within-peptide** column. The pooled column is reported only to show how much a
single pooled AUC overstates things on a 12-peptide dataset whose binder rates span
0.007 to 0.786.
"""),
]
nb=json.load(open(NB)); nb["cells"]=cells
json.dump(nb,open(NB,"w"),indent=1)
print(f"wrote {NB}: {len(cells)} cells")
