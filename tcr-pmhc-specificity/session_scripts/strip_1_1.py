import json, shutil, re
SP = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
NB = "1_1_analysis_biophys.ipynb"
shutil.copy(NB, f"{SP}/1_1_prestrip_backup.ipynb")
nb = json.load(open(NB)); C = nb["cells"]
def idx(needle):
    for i, c in enumerate(C):
        if needle in "".join(c["source"]): return i
    raise KeyError(needle)
def put(i, s):
    C[i]["source"] = s.strip("\n")
    if C[i]["cell_type"] == "code": C[i]["outputs"] = []; C[i]["execution_count"] = None

put(0, """
# Biophysical features: does PyRosetta or interface-bond information beat AF2 alone?

Three nested feature sets, each trained as a Random Forest over **50 repeated splits**:

| set | features |
|---|---|
| **A** | full AF2 — the 23 features the deployed model uses |
| **B** | AF2 + PyRosetta interface energetics (29) |
| **C** | AF2 + PyRosetta + interface bond counts (41) |

Set A is exactly the feature set of `res_af2_v4_allimmrep` (`2_0_RF_models_v3.ipynb`), so
B and C measure what PyRosetta and bonds would add **on top of the deployed model**.

Every run draws one stratified 80/20 split and fits all three sets **on that same split**,
so the AUCs are paired run by run and differences are not split noise. Reported metric is
pooled ROC-AUC.
""")

# --- run loop: drop the within-peptide column -------------------------------
i = idx("rows = []\nfor run in range(N_RUNS):")
put(i, '''rows = []
for run in range(N_RUNS):
    tr_idx, te_idx = train_test_split(
        np.arange(len(df)), test_size=TEST_SIZE, random_state=run,
        stratify=df["positive"])
    tr, te = df.iloc[tr_idx], df.iloc[te_idx]
    for name, feats in FEATURE_SETS.items():
        rf = RandomForestClassifier(random_state=run, **RF_PARAMS).fit(tr[feats], tr["positive"])
        p = rf.predict_proba(te[feats])[:, 1]
        rows.append({"run": run, "feature_set": name,
                     "auc": roc_auc_score(te["positive"], p)})
res = pd.DataFrame(rows)
print(f"{N_RUNS} runs x {len(FEATURE_SETS)} feature sets = {len(res)} fits\\n")

summary = res.groupby("feature_set")["auc"].agg(["mean", "std", "min", "max"]).round(3)
display(summary)
''')

# --- stats: single metric ---------------------------------------------------
i = idx("def paired_tests(metric)")
put(i, '''order = list(FEATURE_SETS)
wide = res.pivot(index="run", columns="feature_set", values="auc")[order]

out = []
for a, b in combinations(order, 2):
    diff = wide[a] - wide[b]
    stat, p = wilcoxon(diff)
    out.append({"set_1": a, "set_2": b, "median_diff": diff.median(),
                "mean_diff": diff.mean(), "wins_1": int((diff > 0).sum()),
                "n": len(diff), "wilcoxon": stat, "p_value": p})
stats_all = pd.DataFrame(out)
stats_all["p_fdr_bh"] = multipletests(stats_all["p_value"], method="fdr_bh")[1]
stats_all["sig"] = stats_all["p_fdr_bh"].apply(stars)
display(stats_all.round(4))

print("median difference, set_1 minus set_2 (positive = set_1 better):")
for _, r in stats_all.iterrows():
    print(f"   {r.set_1:28s} vs {r.set_2:28s} {r.median_diff:+.4f}  "
          f"{r.sig:3s} (q={r.p_fdr_bh:.3g}, wins {r.wins_1}/{r.n})")
''')

# --- figure: one panel ------------------------------------------------------
i = idx("af2_vs_af2_pyrosetta_bars.pdf")
put(i, '''# --- AF2 vs AF2 + PyRosetta: bar + SD ----------------------------------------
PAIR = ["A: full AF2", "B: AF2 + pyrosetta"]
pair = res[res.feature_set.isin(PAIR)]
colors = {PAIR[0]: "#4C72B0", PAIR[1]: "#DD8452"}
INK = "#1A1A1A"

fig, ax = plt.subplots(figsize=(5.2, 4.6))
g = pair.groupby("feature_set")["auc"].agg(["mean", "std"]).loc[PAIR]
ax.bar(range(len(PAIR)), g["mean"], yerr=g["std"], capsize=6, width=0.6,
       color=[colors[k] for k in PAIR], edgecolor="black", linewidth=.6,
       error_kw=dict(ecolor="black", lw=1.2))
for i_, k in enumerate(PAIR):
    v = pair.loc[pair.feature_set == k, "auc"].values
    ax.scatter(np.random.default_rng(0).normal(i_, 0.055, len(v)), v,
               s=7, color="black", alpha=.45, zorder=3)
ax.axhline(0.5, color="grey", ls="--", lw=1)

r = stats_all[(stats_all.set_1 == PAIR[0]) & (stats_all.set_2 == PAIR[1])].iloc[0]
top = (g["mean"] + g["std"]).max(); y = top + 0.012
ax.plot([0, 0, 1, 1], [y, y + .004, y + .004, y], color="black", lw=1)
ax.text(.5, y + .006, f"{r.sig}   q={r.p_fdr_bh:.2g}", ha="center", va="bottom", fontsize=9)

ax.set_xticks(range(len(PAIR)))
ax.set_xticklabels(["AF2\\n(23 features)", "AF2 + PyRosetta\\n(29 features)"], fontsize=9)
ax.set_ylabel("ROC-AUC"); ax.set_ylim(min(0.45, pair.auc.min() - .05), y + .03)
ax.set_title(f"Does PyRosetta add anything on top of AF2?\\nmean ± SD over {N_RUNS} paired splits",
             fontsize=10)
plt.tight_layout()
plt.savefig("figures/af2_vs_af2_pyrosetta_bars.pdf", bbox_inches="tight")
plt.show()

print(pair.groupby("feature_set")["auc"].agg(["mean", "std"]).loc[PAIR].round(4).to_string())
print(f"\\nAF2 minus AF2+PyRosetta = {r.median_diff:+.4f} (median), {r.sig}, "
      f"q={r.p_fdr_bh:.3g}, AF2 wins {r.wins_1}/{r.n} runs")
''')

# --- summary ----------------------------------------------------------------
put(idx("## Summary"), """
## Summary

- `summary` — mean/sd pooled AUC per feature set over the 50 runs.
- `stats_all` — paired Wilcoxon between sets, FDR corrected.
- `res` — the raw per-run AUCs if you want to re-plot or test differently.
""")

json.dump(nb, open(NB, "w"), indent=1)
txt = "\n".join("".join(c["source"]) for c in C)
print(f"1_1: within-pep {len(re.findall(r'within[_ -]pep', txt, re.I))} | "
      f"other {len(re.findall(r'unseen|generalis|LOPO|seen-epitope|new epitope', txt, re.I))}")
