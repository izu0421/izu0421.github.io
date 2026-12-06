import json, shutil, re
SP = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
NB = "1_0_pae_vs_af2_features.ipynb"
shutil.copy(NB, f"{SP}/1_0_prestrip_backup.ipynb")
nb = json.load(open(NB)); C = nb["cells"]
def idx(needle):
    for i, c in enumerate(C):
        if needle in "".join(c["source"]): return i
    raise KeyError(needle)
def put(i, s):
    C[i]["source"] = s.strip("\n")
    if C[i]["cell_type"] == "code": C[i]["outputs"] = []; C[i]["execution_count"] = None

put(0, """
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
60 peptides — so these numbers are on the same data the deployed model is trained on.

Every run draws one stratified 80/20 split and fits all three sets **on that same split**,
so the AUCs are paired run by run and differences are not split noise. Reported metric is
pooled ROC-AUC.

**Part 2** then asks which *type* of model to use, over eleven classifiers on the same
pool and features.
""")

# --- run loop ---------------------------------------------------------------
put(idx("rows = []\nfor run in range(N_RUNS):"), '''rows = []
for run in range(N_RUNS):
    tr_i, te_i = train_test_split(np.arange(len(df)), test_size=TEST_SIZE,
                                  random_state=run, stratify=df["positive"])
    tr, te = df.iloc[tr_i], df.iloc[te_i]
    for name, feats in FEATURE_SETS.items():
        rf = RandomForestClassifier(random_state=run, **RF_PARAMS).fit(tr[feats], tr["positive"])
        p = rf.predict_proba(te[feats])[:, 1]
        rows.append({"run": run, "feature_set": name,
                     "auc": roc_auc_score(te["positive"], p)})
res = pd.DataFrame(rows)
print(f"{N_RUNS} runs x {len(FEATURE_SETS)} feature sets = {len(res)} fits\\n")
res.groupby("feature_set")["auc"].agg(["mean", "std", "min", "max"]).round(3)
''')

# --- stats ------------------------------------------------------------------
put(idx("def paired_tests(metric)"), '''order = list(FEATURE_SETS)
wide = res.pivot(index="run", columns="feature_set", values="auc")[order]

out = []
for a, b in combinations(order, 2):
    diff = wide[a] - wide[b]
    stat, p = wilcoxon(diff)
    out.append({"set_1": a, "set_2": b, "median_diff": diff.median(),
                "wins_1": int((diff > 0).sum()), "n": len(diff), "p_value": p})
stats_all = pd.DataFrame(out)
stats_all["p_fdr_bh"] = multipletests(stats_all["p_value"], method="fdr_bh")[1]
stats_all["sig"] = stats_all["p_fdr_bh"].apply(stars)
display(stats_all.round(4))

print("median difference, set_1 minus set_2 (positive = set_1 better):")
for _, r in stats_all.iterrows():
    print(f"   {r.set_1:24s} vs {r.set_2:24s} {r.median_diff:+.4f}  "
          f"{r.sig:3s} (q={r.p_fdr_bh:.3g}, wins {r.wins_1}/{r.n})")
''')

# --- figure -----------------------------------------------------------------
put(idx("pae_only_vs_af2_components.pdf"), '''# Figure: the single summary feature against the full 23 the model uses.
# Set B (the 22 components alone) stays in `res` / `stats_all` but is left out here.
PAIR = ["A: pmhc_tcr_pae only", "C: all 23"]
palette = {PAIR[0]: "#3B7EA1", PAIR[1]: "#55A868"}
INK = "#1A1A1A"

fig, ax = plt.subplots(figsize=(4.8, 4.4))
g = res[res.feature_set.isin(PAIR)].groupby("feature_set")["auc"] \\
       .agg(["mean", "std"]).loc[PAIR]
ax.bar(range(len(PAIR)), g["mean"], yerr=g["std"], capsize=7, width=0.6,
       color=[palette[k] for k in PAIR], edgecolor="black", linewidth=.6,
       error_kw=dict(ecolor="black", lw=1.2))
for i_, k in enumerate(PAIR):
    ax.text(i_, g.loc[k, "mean"] / 2, f"{g.loc[k, 'mean']:.3f}", ha="center",
            va="center", fontsize=11, color="white", fontweight="bold")
ax.axhline(0.5, color="grey", ls="--", lw=1)

r = stats_all[(stats_all.set_1 == PAIR[0]) & (stats_all.set_2 == PAIR[1])].iloc[0]
y = (g["mean"] + g["std"]).max() + 0.02
ax.plot([0, 0, 1, 1], [y, y + .006, y + .006, y], color="black", lw=1)
ax.text(.5, y + .009, f"{r.sig}   q={r.p_fdr_bh:.2g}", ha="center", va="bottom",
        fontsize=9, color=INK)

ax.set_xticks(range(len(PAIR)))
ax.set_xticklabels(["pmhc_tcr_pae\\n(1 feature)", "all AF2\\n(23 features)"],
                   fontsize=9.5, color=INK)
ax.set_ylabel("ROC-AUC", color=INK); ax.set_ylim(0, y + 0.06)
ax.set_title(f"One summary feature vs the full AF2 set\\nmean ± SD over {N_RUNS} paired splits",
             fontsize=10, color=INK)
plt.tight_layout()
plt.savefig("figures/pae_only_vs_af2_components.pdf", bbox_inches="tight")
plt.show()
print(g.round(4).to_string())
''')

# --- part 2 intro -----------------------------------------------------------
put(idx("# Part 2 — Which type of model?"), """
---

# Part 2 — Which type of model?

Eleven classifiers on the **same full pool** and the same 23 AF2 features, scored by
5-fold stratified cross-validation. Preprocessing (impute + scale, where the model needs
it) is fitted inside each fold, so nothing leaks across the split.

Two notes on the setup:

**`class_weight="balanced"`.** The pool is 26% positive, so the `{0: 1, 1: 10}` weighting
used in earlier versions over-corrects; `balanced` is what the deployed model uses, which
keeps this comparison aligned with it.

**An `AUC` column is added** to the seven threshold metrics. Those seven are all computed
at a 0.5 cut, so they reward whichever model happens to sit well against that threshold;
AUC is threshold-free and ranks the models on separation alone.
""")

# --- benchmark loop ---------------------------------------------------------
put(idx("rows = []\nfor name, est in MODELS.items():"), '''def _wrap(name, est):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if name in NEEDS_SCALING:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", est))
    return Pipeline(steps)

rows = []
for name, est in MODELS.items():
    pipe = _wrap(name, est)
    yhat = cross_val_predict(pipe, X, y, cv=cv, n_jobs=1)              # out-of-fold labels
    try:                                                                # out-of-fold scores
        score = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    except AttributeError:
        score = cross_val_predict(pipe, X, y, cv=cv, method="decision_function", n_jobs=1)

    tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
    rows.append({
        "model": name,
        "Accuracy":          accuracy_score(y, yhat),
        "Precision":         precision_score(y, yhat, zero_division=0),
        "Recall":            recall_score(y, yhat, zero_division=0),
        "F1":                f1_score(y, yhat, zero_division=0),
        "FPR":               fp / (fp + tn) if (fp + tn) else np.nan,
        "FNR":               fn / (fn + tp) if (fn + tp) else np.nan,
        "Balanced accuracy": balanced_accuracy_score(y, yhat),
        "AUC":               roc_auc_score(y, score),
    })
    print(f"  {name:34s} bal-acc {rows[-1]['Balanced accuracy']:.3f}  "
          f"AUC {rows[-1]['AUC']:.3f}")

bench = (pd.DataFrame(rows).set_index("model")
           .sort_values("AUC", ascending=False))
bench.round(3)
''')

# --- heatmap ----------------------------------------------------------------
put(idx("METRIC_COLS = ["), '''METRIC_COLS = ["Accuracy", "Precision", "Recall", "F1", "FPR", "FNR",
               "Balanced accuracy", "AUC"]
LOWER_IS_BETTER = {"FPR", "FNR"}

vals = bench[METRIC_COLS]
goodness = vals.copy()
for c in LOWER_IS_BETTER:
    goodness[c] = 1 - goodness[c]

fig, ax = plt.subplots(figsize=(8.4, 5.6))
sns.heatmap(goodness, annot=vals, fmt=".2f", cmap="RdBu_r", vmin=0, vmax=1,
            linewidths=0.6, linecolor="white", ax=ax, annot_kws={"size": 9},
            cbar_kws={"label": "goodness (FPR/FNR inverted)", "shrink": 0.7})
ax.set_title("Model performance metrics", fontsize=13, pad=12)
ax.set_xlabel(""); ax.set_ylabel("")
ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=9.5)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9.5)

if "Random Forest" in bench.index:
    r = list(bench.index).index("Random Forest")
    ax.add_patch(plt.Rectangle((-0.02, r), len(METRIC_COLS), 1, fill=False,
                               edgecolor="black", lw=2, clip_on=False))
    ax.get_yticklabels()[r].set_fontweight("bold")

plt.tight_layout()
plt.savefig("figures/model_type_comparison_heatmap.pdf", bbox_inches="tight")
plt.show()
''')

# --- ranking comparison -----------------------------------------------------
put(idx("rank_balacc"), '''# The seven threshold metrics are all taken at a 0.5 cut, so they can rank a model
# highly just for sitting well against that threshold. Compare against AUC.
cmp = bench[["Balanced accuracy", "AUC"]].copy()
cmp["rank_balacc"] = cmp["Balanced accuracy"].rank(ascending=False).astype(int)
cmp["rank_auc"]    = cmp["AUC"].rank(ascending=False).astype(int)
print("ranking by threshold metric vs by AUC\\n")
print(cmp.sort_values("AUC", ascending=False).round(3).to_string())
print(f"\\nSpearman(balanced accuracy, AUC) = "
      f"{cmp['Balanced accuracy'].corr(cmp['AUC'], method='spearman'):+.3f}")
print(f"\\ntop by balanced accuracy: {cmp['Balanced accuracy'].idxmax()}")
print(f"top by AUC              : {cmp['AUC'].idxmax()}")
''')

put(idx("## Summary"), """
## Summary

**Part 1** — `res` / `stats_all`: `pmhc_tcr_pae` on its own against the 22 component AF2
features and against all 23, over 50 paired splits.

**Part 2** — `bench`: eleven model types on the same pool and features, 5-fold CV, with
the heatmap in `figures/model_type_comparison_heatmap.pdf`.

The last cell is worth reading before picking a model: the seven threshold metrics are all
taken at a 0.5 cut and can rank a model highly simply for sitting well against it, so they
disagree with AUC at the top of the table.

No weights are saved here — this notebook only compares. The deployed model is trained
and saved in `2_0_RF_models_v3.ipynb`.
""")

json.dump(nb, open(NB, "w"), indent=1)
txt = "\n".join("".join(c["source"]) for c in C)
print(f"1_0: within-pep {len(re.findall(r'within[_ -]pep', txt, re.I))} | "
      f"other {len(re.findall(r'unseen|generalis|LOPO|seen-epitope|new epitope', txt, re.I))}")
