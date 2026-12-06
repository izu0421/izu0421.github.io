import json, shutil
SP = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
NB = "2_1_tcrvdb_validation.ipynb"
shutil.copy(NB, f"{SP}/2_1_prestrip_backup.ipynb")
nb = json.load(open(NB)); C = nb["cells"]
def idx(needle, kind=None):
    for i, c in enumerate(C):
        if needle in "".join(c["source"]) and (kind is None or c["cell_type"] == kind):
            return i
    raise KeyError(needle)
def put(i, s):
    C[i]["source"] = s.strip("\n")
    if C[i]["cell_type"] == "code":
        C[i]["outputs"] = []; C[i]["execution_count"] = None

# --- header -----------------------------------------------------------------
put(0, """
# 2_1 — TCRvdb validation

Validation of the model trained in `2_0_RF_models_v3.ipynb` on the TCRvdb set prepared by
`0_0_prepare_datasets.ipynb` (636 rows).

No TCRvdb row is in the training pool — `0_0` strips every exact `(cdr3a, cdr3b, peptide)`
duplicate — and section 1 asserts that rather than assuming it.

Reported metric is **pooled ROC-AUC** over the test set, alongside the model's own
reported AUC and the ensemble AUC so the three are not confused.
""")

# --- leakage check ----------------------------------------------------------
put(idx("shared_rows = sum"), '''TCR_KEY = ["cdr3a", "cdr3b", "peptide"]
train_keys = set(map(tuple, train[TCR_KEY].astype(str).values))
shared_rows = sum(tuple(r) in train_keys for r in test[TCR_KEY].astype(str).values)

print(f"test rows whose exact TCR+peptide is in training : {shared_rows}")
assert shared_rows == 0, "test rows leaked into training"
print(f"test set: {len(test)} rows, {int(test.positive.sum())} positive "
      f"({test.positive.mean():.3f})")
''')
put(idx("## 1. Leakage check", "markdown"), "## 1. Leakage check")

# --- headline AUCs ----------------------------------------------------------
put(idx("auc_summary = pd.DataFrame"), '''# --- the three AUCs that are easily confused ----------------------------------
# 1. what the training notebook reports  - each forest on its OWN fold, averaged.
#    This is what figures/v4_mean_roc.pdf draws in red; it is NOT the ensemble.
# 2. the ensemble on the internal holdout - the 15% 2_0 keeps out of every forest.
# 3. the ensemble on TCRvdb               - this test set.
from sklearn.model_selection import train_test_split as _tts

metrics = pd.read_csv(f"{MODEL_PREFIX}.metrics.csv")
reported = metrics["auc"].mean()

# reconstruct 2_0's internal holdout exactly (same split, same seed)
_, hold = _tts(train, test_size=0.15, random_state=0, stratify=train["positive"])
p_hold = predict_with_ensemble(models, FEATURES, hold)[0]

auc_summary = pd.DataFrame({
    "AUC": [reported,
            roc_auc_score(hold.positive, p_hold),
            roc_auc_score(test.positive, test.prediction)],
    "n":   [f"{len(metrics)} runs", f"{len(hold):,} rows", f"{len(test):,} rows"],
}, index=["model's reported AUC (mean per-run, single forest)",
          "ensemble AUC (internal holdout)",
          "ensemble AUC (TCRvdb)"])
display(auc_summary.round(3))

print(f"ensemble over a single forest : {auc_summary.AUC.iloc[1] - reported:+.3f}")
print(f"internal -> TCRvdb            : {auc_summary.AUC.iloc[2] - auc_summary.AUC.iloc[1]:+.3f}")
''')

# --- performance table ------------------------------------------------------
put(idx("def summarise(d, thresholds"), '''def summarise(d, thresholds=(0.3, 0.5, 0.7)):
    y, s = d.positive, d.prediction
    out = {"n": len(d), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum()),
           "base_rate": y.mean()}
    out["auc"]   = roc_auc_score(y, s)
    out["auprc"] = average_precision_score(y, s)
    for t in thresholds:
        tn, fp, fn, tp = confusion_matrix(y, (s >= t).astype(int), labels=[0, 1]).ravel()
        out[f"acc@{t}"] = (tp + tn) / len(d)
        out[f"TPR@{t}"] = tp / (tp + fn) if (tp + fn) else np.nan
        out[f"FPR@{t}"] = fp / (fp + tn) if (fp + tn) else np.nan
    return pd.Series(out)

res = summarise(test).rename("TCRvdb").to_frame().T
display(res.round(3))
print(f"pooled AUC = {res.auc.iloc[0]:.3f}   AUPRC = {res.auprc.iloc[0]:.3f} "
      f"(base rate {res.base_rate.iloc[0]:.3f})")
''')

# --- single-feature benchmark ----------------------------------------------
put(idx("CANDIDATES = {"), '''# Is the trained model better than simply reading one AF2 column?
# Scores are oriented so that higher = more likely binder.
CANDIDATES = {
    "model (RF ensemble)":        lambda d: d.prediction,
    "-pae_0_2  (MHC<->TCRa)":     lambda d: -d.model_2_ptm_ft4_pae_0_2,
    "-pmhc_tcr_pae":              lambda d: -d.pmhc_tcr_pae,
    "plddt_1   (peptide chain)":  lambda d: d.model_2_ptm_ft4_plddt_1,
    "-pae_1_2  (peptide<->TCRa)": lambda d: -d.model_2_ptm_ft4_pae_1_2,
}
bench = (pd.DataFrame([{"score": n, "AUC": roc_auc_score(test.positive, f(test))}
                       for n, f in CANDIDATES.items()])
           .set_index("score").sort_values("AUC", ascending=False).round(3))
display(bench)
best = bench.index[0]
if best != "model (RF ensemble)":
    print(f"NOTE: '{best}' beats the trained model "
          f"({bench.AUC.iloc[0]:.3f} vs {bench.loc['model (RF ensemble)', 'AUC']:.3f}).")
''')

# --- plots ------------------------------------------------------------------
put(idx("fig, axes = plt.subplots(1, 3"), '''fig, axes = plt.subplots(1, 3, figsize=(13, 4))

ax = axes[0]
fpr, tpr, _ = roc_curve(test.positive, test.prediction)
ax.plot(fpr, tpr, lw=2,
        label=f"RF ensemble (AUC={roc_auc_score(test.positive, test.prediction):.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC on TCRvdb"); ax.legend(fontsize=8)

ax = axes[1]
prec, rec, _ = precision_recall_curve(test.positive, test.prediction)
ax.plot(rec, prec, lw=2,
        label=f"AUPRC={average_precision_score(test.positive, test.prediction):.3f}")
ax.axhline(test.positive.mean(), ls="--", lw=.8, color="grey", label="base rate")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall")
ax.legend(fontsize=8)

ax = axes[2]
sns.violinplot(data=test, x="positive", y="prediction", hue="positive",
               cut=0, legend=False, ax=ax)
ax.set_xticks([0, 1]); ax.set_xticklabels(["non-binder", "binder"])
ax.set_xlabel(""); ax.set_title("score by true label")

plt.tight_layout()
plt.savefig("figures/tcrvdb_validation.pdf", format="pdf")
plt.show()
''')

# --- summary ----------------------------------------------------------------
put(idx("## Summary", "markdown"), """
## Summary

- Section 1 asserts no TCRvdb row appears in the training pool.
- `auc_summary` separates the model's reported per-run AUC, the ensemble on the internal
  holdout, and the ensemble on TCRvdb.
- `res` gives pooled AUC, AUPRC and threshold behaviour on TCRvdb.
- `bench` compares the model against the best single AF2 column — record whichever wins.
""")

# drop any now-orphaned per-peptide cell
for i in range(len(C) - 1, -1, -1):
    s = "".join(C[i]["source"])
    if "per_pep" in s and "epitope_status" in s:
        C.pop(i)

json.dump(nb, open(NB, "w"), indent=1)
print(f"2_1 stripped -> {len(C)} cells")
