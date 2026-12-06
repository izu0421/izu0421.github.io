import json, shutil
SP = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
NB = "1_3_analysis_biophys_by_peptide.ipynb"
shutil.copy(NB, f"{SP}/1_3_backup.ipynb")
nb = json.load(open(NB))
old = nb["cells"]
def C(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n")}
def M(s): return {"cell_type":"markdown","metadata":{},"source":s.strip("\n")}

cells = [
M("""
# Biophysical features, analysed **by peptide**: PAE-derived vs PyRosetta

By-peptide version of `1_1_analysis_biophys.ipynb`.

`1_1` pools all rows together. In this dataset that is misleading: there are only **12 peptides**,
their binder rates run from **0.007 (ATIGTAMYK) to 0.786 (AVFDRKSDAK)**, and most structural
features are strongly determined by peptide identity. A feature can therefore look discriminative
simply because it reports *which peptide* a row is, and a model can score well by memorising each
peptide's binder rate rather than by learning anything about TCR recognition.

Everything here is reworked so that only **within-peptide** discrimination counts:

| section | `1_1` (pooled) | this notebook (by peptide) |
|---|---|---|
| 2. univariate | one AUC over all rows | AUC computed **inside each peptide**, then averaged |
| 3. correlation | raw Pearson r | r after **centring each feature within peptide** |
| 4. multivariate | `train_test_split(stratify=y)` | **leave-one-peptide-out** (LOPO) |
| 5. cross-validation | `StratifiedKFold(5)` | LOPO folds; Wilcoxon paired **by peptide** |

Pooled numbers are kept alongside throughout so the size of the gap is visible.
"""),
C("".join(old[1]["source"])),
M("## 1. Load data, define feature groups, and check the peptide structure"),
C("""
df = pd.read_csv("dt/combined_df_merged_stats_pyrosetta_BEAM2.csv")
df["positive"] = (df["type"] == "binder").astype(int)
df["type"].value_counts()
"""),
C("".join(old[4]["source"])),
C("""df[pae_features + pyrosetta_features].isna().sum().to_frame("n_missing")"""),
M("""
### The reason this notebook exists

Below: how many rows each peptide has, and what fraction of them are binders. The spread in
`binder_rate` is what a pooled analysis can exploit without learning anything about TCR binding.
`eta_sq` then reports, for each feature, the fraction of its total variance explained by peptide
identity alone — i.e. how much of the feature is just a peptide fingerprint.
"""),
C("""
GROUP = "peptide"          # grouping variable used for every by-peptide analysis below
ALL_FEATURES = pae_features + pyrosetta_features

peptide_table = (
    df.groupby(GROUP)
      .agg(n=("positive", "size"),
           n_binder=("positive", "sum"),
           binder_rate=("positive", "mean"))
      .sort_values("n", ascending=False)
)
peptide_table["binder_rate"] = peptide_table["binder_rate"].round(3)
print(f"{len(peptide_table)} peptides, {len(df)} rows, "
      f"binder rate {peptide_table.binder_rate.min():.3f} - {peptide_table.binder_rate.max():.3f}")
peptide_table
"""),
C("""
def eta_squared(frame, feat, group=GROUP):
    \"\"\"Fraction of a feature's variance explained by group identity (0 = none, 1 = all).\"\"\"
    x = frame[feat]
    m = x.notna()
    x, g = x[m], frame[group][m]
    within = ((x - g.map(x.groupby(g).mean())) ** 2).sum()
    total = ((x - x.mean()) ** 2).sum()
    return 1 - within / total if total > 0 else np.nan

eta = (pd.Series({f: eta_squared(df, f) for f in ALL_FEATURES}, name="eta_sq")
         .sort_values(ascending=False).to_frame())
eta["group"] = ["pae" if f in pae_features else "pyrosetta" for f in eta.index]

fig, ax = plt.subplots(figsize=(7, 6))
sns.barplot(data=eta.reset_index(names="feature"), y="feature", x="eta_sq", hue="group",
            palette={"pae": "#4C72B0", "pyrosetta": "#DD8452"}, dodge=False, ax=ax)
ax.axvline(0.5, color="grey", linestyle="--", linewidth=1)
ax.set_xlabel("fraction of variance explained by peptide identity (eta squared)")
ax.set_ylabel("")
ax.set_title("How much of each feature is just peptide identity?")
plt.tight_layout()
plt.savefig("figures/by_peptide_feature_identity_eta2.pdf", bbox_inches="tight")
plt.show()

print(f"{int((eta.eta_sq > 0.5).sum())} of {len(eta)} features are >50% peptide identity")
"""),
M("""
## 2. Univariate: does each feature separate binders from non-binders **within a peptide**?

For every feature we compute, inside each peptide separately, the single-feature ROC-AUC and a
Mann-Whitney U test. Peptides need both classes and at least `MIN_N` rows to contribute.

The per-peptide AUCs are then combined two ways:
- `auc_within` — mean AUC across peptides, **oriented using a single global direction** per feature
  so that flipping sign per peptide cannot manufacture signal.
- `auc_pooled` — the `1_1` number, for comparison.

p-values come from a Wilcoxon signed-rank test of the per-peptide AUCs against 0.5, so each
peptide counts once rather than each row.
"""),
C("""
MIN_N = 30      # minimum rows for a peptide to contribute an AUC
MIN_CLASS = 5   # minimum rows in each class

def per_peptide_auc(frame, feat, group=GROUP, min_n=MIN_N, min_class=MIN_CLASS):
    \"\"\"AUC of `feat` within each group. Sign is NOT flipped per group.\"\"\"
    out = {}
    for g, sub in frame.groupby(group):
        sub = sub[[feat, "positive"]].dropna()
        if len(sub) < min_n or sub["positive"].nunique() < 2:
            continue
        if min(sub["positive"].sum(), (sub["positive"] == 0).sum()) < min_class:
            continue
        out[g] = roc_auc_score(sub["positive"], sub[feat])
    return pd.Series(out, dtype=float)

def univariate_by_peptide(frame, features, group_label):
    rows, per_pep = [], {}
    for feat in features:
        aucs = per_peptide_auc(frame, feat)
        if aucs.empty:
            continue
        # one global orientation for the feature, chosen on the mean
        flip = aucs.mean() < 0.5
        aucs_oriented = 1 - aucs if flip else aucs
        per_pep[feat] = aucs_oriented

        pooled = roc_auc_score(frame["positive"], frame[feat])
        pooled_oriented = 1 - pooled if flip else pooled

        # peptide-level test: are the within-peptide AUCs above chance?
        try:
            _, p_val = wilcoxon(aucs_oriented - 0.5)
        except ValueError:
            p_val = np.nan

        rows.append({
            "feature": feat,
            "group": group_label,
            "auc_within": aucs_oriented.mean(),
            "auc_within_sd": aucs_oriented.std(ddof=1),
            "auc_pooled": pooled_oriented,
            "inflation": pooled_oriented - aucs_oriented.mean(),
            "n_peptides": len(aucs_oriented),
            "n_pep_above_0.5": int((aucs_oriented > 0.5).sum()),
            "direction": "lower = binder" if flip else "higher = binder",
            "p_value": p_val,
        })
    return pd.DataFrame(rows), pd.DataFrame(per_pep)

sum_pae, pp_pae = univariate_by_peptide(df, pae_features, "pae")
sum_pyro, pp_pyro = univariate_by_peptide(df, pyrosetta_features, "pyrosetta")

summary = (pd.concat([sum_pae, sum_pyro], ignore_index=True)
             .sort_values("auc_within", ascending=False).reset_index(drop=True))
summary["p_fdr_bh"] = multipletests(summary["p_value"].fillna(1), method="fdr_bh")[1]
summary["sig"] = summary["p_fdr_bh"].apply(stars)

per_peptide_aucs = pd.concat([pp_pae, pp_pyro], axis=1)   # peptides x features
summary.round(3)
"""),
C("""
# within-peptide AUC vs the pooled AUC that 1_1 reports
plot_df = summary.melt(id_vars=["feature", "group"],
                       value_vars=["auc_within", "auc_pooled"],
                       var_name="metric", value_name="auc")
order = summary.sort_values("auc_within")["feature"]

fig, ax = plt.subplots(figsize=(7.5, 6))
sns.barplot(data=plot_df, y="feature", x="auc", hue="metric", order=order,
            palette={"auc_within": "#4C72B0", "auc_pooled": "#C0C0C0"}, ax=ax)
for i, feat in enumerate(order):
    row = summary.loc[summary["feature"] == feat].iloc[0]
    ax.text(max(row["auc_within"], row["auc_pooled"]) + 0.01, i, row["sig"],
            va="center", fontsize=8)
ax.axvline(0.5, color="grey", linestyle="--", linewidth=1)
ax.set_xlabel("single-feature ROC-AUC")
ax.set_ylabel("")
ax.set_title("Within-peptide vs pooled discriminative power\\n"
             "(grey = the pooled number; blue = what survives inside a peptide)")
ax.legend(title="", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("figures/by_peptide_univariate_auc.pdf", bbox_inches="tight")
plt.show()
"""),
C("""
# per-peptide spread for the best feature in each family
best = (summary.sort_values("auc_within", ascending=False)
               .groupby("group").head(1).set_index("group"))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, grp in zip(axes, ["pae", "pyrosetta"]):
    if grp not in best.index:
        continue
    feat = best.loc[grp, "feature"]
    vals = per_peptide_aucs[feat].dropna().sort_values()
    sns.barplot(x=vals.values, y=vals.index, ax=ax,
                color={"pae": "#4C72B0", "pyrosetta": "#DD8452"}[grp])
    ax.axvline(0.5, color="grey", linestyle="--", linewidth=1)
    ax.axvline(vals.mean(), color="darkred", linewidth=1.5,
               label=f"mean {vals.mean():.3f}")
    ax.set_title(f"{feat}\\n({grp})")
    ax.set_xlabel("AUC within peptide")
    ax.legend()
plt.tight_layout()
plt.savefig("figures/by_peptide_best_feature_per_peptide.pdf", bbox_inches="tight")
plt.show()
"""),
C("""
# full heatmap: every feature x every peptide
fig, ax = plt.subplots(figsize=(9, 7))
hm = per_peptide_aucs.T.loc[summary.sort_values("auc_within", ascending=False)["feature"]]
sns.heatmap(hm, cmap="RdBu_r", center=0.5, vmin=0.2, vmax=0.8,
            annot=True, fmt=".2f", annot_kws={"size": 6},
            cbar_kws={"label": "AUC within peptide"}, ax=ax)
ax.set_title("Within-peptide AUC, every feature x every peptide")
ax.set_xlabel(""); ax.set_ylabel("")
plt.tight_layout()
plt.savefig("figures/by_peptide_auc_heatmap.pdf", bbox_inches="tight")
plt.show()
"""),
M("""
## 3. Cross-correlation, with peptide identity removed

The raw correlation between two features can be driven entirely by both tracking peptide identity.
Centring each feature within its peptide (subtracting the peptide mean) removes that shared
component and leaves the within-peptide covariation.
"""),
C("""
def within_center(frame, features, group=GROUP):
    out = frame[features].copy()
    for f in features:
        out[f] = frame[f] - frame.groupby(group)[f].transform("mean")
    return out

df_centered = within_center(df, ALL_FEATURES)

fig, axes = plt.subplots(1, 2, figsize=(17, 7))
for ax, (mat, ttl) in zip(axes, [
    (df[ALL_FEATURES].corr(), "raw (pooled) correlation"),
    (df_centered.corr(), "after centring within peptide"),
]):
    sns.heatmap(mat, cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True,
                cbar_kws={"label": "Pearson r"}, ax=ax)
    ax.set_title(ttl)
plt.tight_layout()
plt.savefig("figures/by_peptide_correlation_heatmap.pdf", bbox_inches="tight")
plt.show()
"""),
C("""
# PAE x PyRosetta cross-family block, within peptide
cross_raw = pd.DataFrame({p: df[pae_features].corrwith(df[p]) for p in pyrosetta_features})
cross_cen = pd.DataFrame({p: df_centered[pae_features].corrwith(df_centered[p])
                          for p in pyrosetta_features})

fig, axes = plt.subplots(1, 2, figsize=(13, 8), sharey=True)
for ax, (mat, ttl) in zip(axes, [(cross_raw, "raw"), (cross_cen, "within peptide")]):
    sns.heatmap(mat, cmap="RdBu_r", center=0, vmin=-1, vmax=1, annot=True, fmt=".2f",
                annot_kws={"size": 7}, cbar=ax is axes[-1],
                cbar_kws={"label": "Pearson r"}, ax=ax)
    ax.set_title(f"PAE (rows) vs PyRosetta (cols) - {ttl}")
plt.tight_layout()
plt.savefig("figures/by_peptide_cross_correlation_heatmap.pdf", bbox_inches="tight")
plt.show()
"""),
M("""
## 4. Multivariate: PAE vs PyRosetta vs combined, under leave-one-peptide-out

Each fold holds out **one entire peptide**: every row containing it is removed from training, the
model is fitted on the remaining peptides, and scored only on the held-out peptide. Because a fold
contains a single peptide, its AUC is automatically a within-peptide AUC.

The pooled `train_test_split` result from `1_1` is computed alongside as a reference point.
"""),
C("""
feature_sets = {
    "pae": pae_features,
    "pyrosetta": pyrosetta_features,
    "combined": ALL_FEATURES,
}

def make_rf():
    return RandomForestClassifier(
        n_estimators=500, max_depth=5, random_state=0, class_weight="balanced",
    )

lopo_peptides = [
    g for g, sub in df.groupby(GROUP)
    if len(sub) >= MIN_N and sub["positive"].nunique() == 2
    and min(sub["positive"].sum(), (sub["positive"] == 0).sum()) >= MIN_CLASS
]
print(f"LOPO folds ({len(lopo_peptides)}): {', '.join(lopo_peptides)}\\n")

lopo_rows, results = [], {}
for name, feats in feature_sets.items():
    scores, importances = {}, []
    for pep in lopo_peptides:
        tr, te = df[df[GROUP] != pep], df[df[GROUP] == pep]
        rf = make_rf().fit(tr[feats], tr["positive"])
        proba = rf.predict_proba(te[feats])[:, 1]
        scores[pep] = roc_auc_score(te["positive"], proba)
        importances.append(pd.Series(rf.feature_importances_, index=feats))
        lopo_rows.append({"feature_set": name, "peptide": pep, "roc_auc": scores[pep],
                          "n": len(te), "binder_rate": te["positive"].mean()})

    # pooled reference, exactly as 1_1 does it
    Xtr, Xte, ytr, yte = train_test_split(
        df[feats], df["positive"], test_size=0.2, random_state=42, stratify=df["positive"])
    pooled_rf = make_rf().fit(Xtr, ytr)
    pooled_auc = roc_auc_score(yte, pooled_rf.predict_proba(Xte)[:, 1])

    s = pd.Series(scores)
    results[name] = {
        "features": feats,
        "lopo_auc": s.mean(),
        "lopo_sd": s.std(ddof=1),
        "per_peptide": s,
        "pooled_auc": pooled_auc,
        "importances": pd.concat(importances, axis=1).mean(axis=1).sort_values(ascending=False),
    }
    print(f"=== {name} ({len(feats)} features) ===")
    print(f"  LOPO ROC-AUC   : {s.mean():.3f} +- {s.std(ddof=1):.3f}   (n={len(s)} peptides)")
    print(f"  pooled ROC-AUC : {pooled_auc:.3f}   <- what 1_1 reports")
    print(f"  inflation      : {pooled_auc - s.mean():+.3f}\\n")

lopo_df = pd.DataFrame(lopo_rows)
"""),
C("""
colors = {"pae": "#4C72B0", "pyrosetta": "#DD8452", "combined": "#55A868"}

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# left: LOPO vs pooled per feature set
comp = pd.DataFrame({
    "LOPO (held-out peptide)": {k: v["lopo_auc"] for k, v in results.items()},
    "pooled (1_1 split)": {k: v["pooled_auc"] for k, v in results.items()},
}).loc[list(feature_sets)]
comp.plot(kind="bar", ax=axes[0], color=["#4C72B0", "#C0C0C0"], rot=0,
          yerr=pd.DataFrame({"LOPO (held-out peptide)": {k: v["lopo_sd"] for k, v in results.items()},
                             "pooled (1_1 split)": {k: 0 for k in results}}).loc[list(feature_sets)])
axes[0].axhline(0.5, color="grey", linestyle="--", linewidth=1)
axes[0].set_ylabel("ROC-AUC"); axes[0].set_title("LOPO vs pooled")
axes[0].legend(fontsize=8)

# right: per-peptide LOPO AUC
sns.boxplot(data=lopo_df, x="feature_set", y="roc_auc", order=list(feature_sets),
            palette=colors, ax=axes[1])
sns.stripplot(data=lopo_df, x="feature_set", y="roc_auc", order=list(feature_sets),
              color="black", size=5, jitter=True, ax=axes[1])
axes[1].axhline(0.5, color="grey", linestyle="--", linewidth=1)
axes[1].set_title("LOPO AUC, one point per held-out peptide")
axes[1].set_ylabel("ROC-AUC")
plt.tight_layout()
plt.savefig("figures/by_peptide_lopo_vs_pooled.pdf", bbox_inches="tight")
plt.show()
"""),
C("""
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, res) in zip(axes, results.items()):
    imp = res["importances"]
    sns.barplot(x=imp.values, y=imp.index, ax=ax, color=colors[name])
    ax.set_title(f"{name} - mean Gini importance across LOPO folds")
    ax.set_xlabel("Importance"); ax.set_ylabel("")
plt.tight_layout()
plt.savefig("figures/by_peptide_feature_importance.pdf", bbox_inches="tight")
plt.show()
"""),
M("""
### Gini importance is fitted on the training folds, so it still reflects peptide identity

LOPO changes which rows are *tested*, not which are *trained* on, so the trees still split on
whatever best fits the training peptides. To see what actually helps on an unseen peptide, permute
each feature in the held-out fold and measure how much AUC is lost. Features with a **negative**
drop are ones the model would do better without.
"""),
C("""
rng = np.random.default_rng(0)
N_REPEAT = 5

perm_rows = []
for pep in lopo_peptides:
    tr, te = df[df[GROUP] != pep], df[df[GROUP] == pep]
    rf = make_rf().fit(tr[ALL_FEATURES], tr["positive"])
    base = roc_auc_score(te["positive"], rf.predict_proba(te[ALL_FEATURES])[:, 1])
    for f in ALL_FEATURES:
        X = te[ALL_FEATURES].copy()
        vals = X[f].to_numpy().copy()
        got = []
        for _ in range(N_REPEAT):
            rng.shuffle(vals)
            X[f] = vals
            got.append(roc_auc_score(te["positive"], rf.predict_proba(X)[:, 1]))
        perm_rows.append({"peptide": pep, "feature": f, "drop": base - np.mean(got)})

perm = pd.DataFrame(perm_rows)
perm_mean = perm.groupby("feature")["drop"].mean().sort_values(ascending=False)

imp_cmp = pd.DataFrame({
    "gini (train fit)": results["combined"]["importances"],
    "permutation (held-out peptide)": perm_mean,
})
imp_cmp["gini_rank"] = imp_cmp.iloc[:, 0].rank(ascending=False).astype(int)
imp_cmp["perm_rank"] = imp_cmp.iloc[:, 1].rank(ascending=False).astype(int)

fig, ax = plt.subplots(figsize=(7, 6))
o = perm_mean.index
sns.barplot(x=perm_mean.loc[o].values, y=list(o), ax=ax,
            palette=["#4C72B0" if f in pae_features else "#DD8452" for f in o])
ax.axvline(0, color="black", linewidth=1)
ax.set_xlabel("held-out AUC lost when the feature is shuffled")
ax.set_ylabel("")
ax.set_title("Permutation importance on the held-out peptide\\n(negative = the model is better without it)")
plt.tight_layout()
plt.savefig("figures/by_peptide_permutation_importance.pdf", bbox_inches="tight")
plt.show()

print(f"Spearman(gini, permutation) = "
      f"{imp_cmp.iloc[:, 0].corr(imp_cmp.iloc[:, 1], method='spearman'):+.3f}")
imp_cmp.round(4)
"""),
M("""
## 5. Are the feature sets significantly different? Paired **by peptide**

`1_1` pairs Wilcoxon across the 5 CV folds, which are arbitrary partitions of the same rows. Here
the natural pairing unit is the peptide: each feature set is scored on the same held-out peptides,
so the tests are paired 1:1 across peptides and each peptide contributes one observation.
"""),
C("""
cv_order = ["pyrosetta", "pae", "combined"]
wide_cv = lopo_df.pivot(index="peptide", columns="feature_set", values="roc_auc")[cv_order]

pair_rows = []
for m1, m2 in combinations(cv_order, 2):
    stat, p = wilcoxon(wide_cv[m1], wide_cv[m2])
    pair_rows.append({"method_1": m1, "method_2": m2,
                      "median_auc_diff": (wide_cv[m1] - wide_cv[m2]).median(),
                      "wilcoxon_stat": stat, "p_value": p})
cv_pairwise_stats = pd.DataFrame(pair_rows)
cv_pairwise_stats["p_fdr_bh"] = multipletests(cv_pairwise_stats["p_value"], method="fdr_bh")[1]
cv_pairwise_stats["sig"] = cv_pairwise_stats["p_fdr_bh"].apply(stars)

# also: is each feature set better than chance across peptides?
vs_chance = pd.DataFrame([
    {"feature_set": m,
     "mean_auc": wide_cv[m].mean(),
     "p_value": wilcoxon(wide_cv[m] - 0.5).pvalue}
    for m in cv_order
])
vs_chance["p_fdr_bh"] = multipletests(vs_chance["p_value"], method="fdr_bh")[1]
vs_chance["sig"] = vs_chance["p_fdr_bh"].apply(stars)

fig, ax = plt.subplots(figsize=(5.5, 5))
sns.boxplot(data=lopo_df, x="feature_set", y="roc_auc", order=cv_order, palette=colors, ax=ax)
sns.stripplot(data=lopo_df, x="feature_set", y="roc_auc", order=cv_order,
              color="black", size=5, jitter=True, ax=ax)
ax.axhline(0.5, color="grey", linestyle="--", linewidth=1)

positions = {m: i for i, m in enumerate(cv_order)}
stats_sorted = cv_pairwise_stats.copy()
stats_sorted["dist"] = stats_sorted.apply(
    lambda r: abs(positions[r["method_1"]] - positions[r["method_2"]]), axis=1)
stats_sorted = stats_sorted.sort_values("dist")
y_step = 0.05
base = lopo_df["roc_auc"].max() + 0.02
for i, (_, row) in enumerate(stats_sorted.iterrows()):
    x1, x2 = positions[row["method_1"]], positions[row["method_2"]]
    yy = base + i * y_step
    ax.plot([x1, x1, x2, x2], [yy, yy + 0.01, yy + 0.01, yy], color="black", linewidth=1)
    ax.text((x1 + x2) / 2, yy + 0.012, row["sig"], ha="center", va="bottom", fontsize=9)
ax.set_ylabel("LOPO ROC-AUC (one point per peptide)")
ax.set_xlabel("")
ax.set_title("Leave-one-peptide-out performance by feature set")
plt.tight_layout()
plt.savefig("figures/by_peptide_lopo_boxplot.pdf", bbox_inches="tight")
plt.show()

display(cv_pairwise_stats.round(4))
display(vs_chance.round(4))
"""),
M("""
## Summary

- `peptide_table` / `eta` (section 1) quantify the confound: 12 peptides, binder rates 0.007-0.786,
  and how much of each feature is just peptide identity.
- `summary` (section 2) ranks every PAE and PyRosetta feature by **within-peptide** AUC, with the
  pooled AUC and the `inflation` between them shown side by side. `per_peptide_aucs` holds the full
  peptide x feature matrix.
- Section 3 contrasts raw correlations with correlations after removing the peptide means.
- `results` / `lopo_df` (section 4) compare the three feature sets under leave-one-peptide-out,
  against the pooled split as a reference, plus permutation importance measured on held-out peptides.
- `cv_pairwise_stats` / `vs_chance` (section 5) test the feature sets against each other and against
  chance, paired by peptide.

Read `auc_within`, `lopo_auc` and the `vs_chance` test as the headline numbers; the pooled
columns are there only to show how much the peptide confound inflates them.
"""),
]
nb["cells"] = cells
json.dump(nb, open(NB, "w"), indent=1)
print(f"wrote {NB}: {len(cells)} cells")
