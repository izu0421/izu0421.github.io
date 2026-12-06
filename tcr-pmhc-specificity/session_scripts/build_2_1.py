import json
NB="2_1_tcrvdb_validation.ipynb"
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip("\n").split("\n")})
def code(s): cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":s.strip("\n").split("\n")})

md(r"""
# 2_1 - validation on the TCRvdb functional screen

Validation of the model trained in `2_0_RF_models_v3.ipynb` against the full
`ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb` screen: **2,034 TCR-pMHC complexes across five
epitopes**, each folded with TCRdock and carrying a functional pos / neg / ambiguous call.

This replaces the earlier 636-row, two-peptide TCRvdb subset. Same database, newer export,
~3x the rows and five epitopes instead of two, so it is the better external estimate.

Four things that decide how to read the numbers:

1. **This export is NOT disjoint from training.** 280 of the 2,034 rows share an exact
   `(cdr3a, cdr3b, peptide)` with the training pool, because both draw on VDJdb and `0_0`
   could only strip the rows it knew about from the older export. Section 1 measures the
   overlap instead of asserting it away, and every headline is reported with and without
   those rows. The effect is small (0.776 -> 0.772) but it has to be stated.

2. **Labels are strict one-hot.** Exactly one of pos / neg / ambiguous is set per row, so
   `pos` is the validated-binder call directly. The 252 ambiguous rows are excluded from
   every AUC, leaving 1,782 scored.

3. **A single raw feature still beats the model.** `-model_2_ptm_ft4_pae_0_2` reaches 0.799
   against the model's 0.776, reproducing on 1,782 rows what the 636-row set showed at
   0.818 vs 0.744. This is no longer attributable to one small test set.

4. **TTDPSFLGRY is a known-bad epitope, not a fair test.** It enters training as 49 rows
   that are all positive with no negatives, so the model memorises a binder template rather
   than learning to discriminate. Holding it out drops its AUC 0.582 -> 0.494 (paired
   bootstrap -0.089, 95% CI [-0.154, -0.022]). Quote TTD with that caveat; see the
   `LEAKY_PEPTIDES` note in `0_0_prepare_datasets.ipynb`.
""")

code(r"""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             precision_recall_curve, confusion_matrix,
                             balanced_accuracy_score)

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
sns.set_style("whitegrid")
Path("figures").mkdir(exist_ok=True)

MODEL_PREFIX = "dt_out/res_af2_v4_allimmrep"
SCREEN_FILE  = "../tcrdock/dt_out/ttd_gil_ylq_nlv_glc/collated_results_w_pae.tsv"
TRAIN_FILE   = "dt/training_pool.tsv"
PANEL_FILE   = "table.tsv"

RNG = np.random.default_rng(0)


def load_rf_ensemble(prefix):
    prefix = Path(prefix)
    models = joblib.load(prefix.with_suffix(".joblib"))
    features = json.loads(prefix.with_suffix(".meta.json").read_text())["features"]
    return models, features


def predict_with_ensemble(models, features, df):
    probas = np.vstack([m.predict_proba(df[features])[:, 1] for m in models])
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


models, FEATURES = load_rf_ensemble(MODEL_PREFIX)
print(f"{len(models)} forests, {len(FEATURES)} features")
""")

code(r"""
screen = pd.read_csv(SCREEN_FILE, sep="\t")
train  = pd.read_csv(TRAIN_FILE, sep="\t", low_memory=False)
panel  = pd.read_csv(PANEL_FILE, sep="\t")

missing = [f for f in FEATURES if f not in screen.columns]
assert not missing, f"screen is missing model features: {missing}"
assert (screen[["pos", "neg", "ambiguous"]].sum(axis=1) == 1).all(), "labels are not one-hot"

print(f"screen : {len(screen)} folded complexes, {screen.peptide.nunique()} epitopes")
print(f"labels : pos={int(screen.pos.sum())} neg={int(screen.neg.sum())} "
      f"ambiguous={int(screen.ambiguous.sum())}")
screen.groupby(["epitope_abbrev", "epitope_organism"])[["pos", "neg", "ambiguous"]].sum()
""")

md("## 1. Overlap with training")

code(r"""
# The older export was stripped from training by 0_0; this newer one was not, so measure
# the overlap rather than assume it is zero.
TCR_KEY = ["cdr3a", "cdr3b", "peptide"]
train_keys = set(map(tuple, train[TCR_KEY].astype(str).values))
screen["in_train"] = [tuple(r) in train_keys for r in screen[TCR_KEY].astype(str).values]

train_peps = set(train.peptide.astype(str))
screen["pep_in_train"] = screen.peptide.isin(train_peps)
screen["n_train_rows"] = screen.peptide.map(train.peptide.value_counts()).fillna(0).astype(int)

print(f"rows sharing an exact TCR+peptide with training: {int(screen.in_train.sum())} / {len(screen)}")
screen.groupby("epitope_abbrev").agg(
    rows=("pos", "size"),
    exact_overlap=("in_train", "sum"),
    train_rows=("n_train_rows", "first"),
    peptide_in_training=("pep_in_train", "first"))
""")

md("## 2. Predict")

code(r"""
screen["prediction"], _ = predict_with_ensemble(models, FEATURES, screen)
screen.to_csv("dt_out/ttd_validation_predictions.tsv", sep="\t", index=False)

# ambiguous rows have no binder/non-binder call, so they cannot enter an AUC
d = screen[screen.ambiguous == 0].copy()
print(f"{len(screen)} scored, {len(d)} labelled pos/neg (base rate {d.pos.mean():.3f})")
""")

code(r"""
# --- the three AUCs that are easily confused ----------------------------------
# 1. what 2_0 reports      - each forest on its OWN fold, averaged. NOT the ensemble.
# 2. the ensemble on 2_0's internal holdout - same data distribution as training.
# 3. the ensemble on this screen            - external, five epitopes.
from sklearn.model_selection import train_test_split as _tts

metrics  = pd.read_csv(f"{MODEL_PREFIX}.metrics.csv")
reported = metrics["auc"].mean()
_, hold  = _tts(train, test_size=0.15, random_state=0, stratify=train["positive"])
p_hold, _ = predict_with_ensemble(models, FEATURES, hold)

auc_summary = pd.DataFrame({
    "AUC": [reported,
            roc_auc_score(hold.positive, p_hold),
            roc_auc_score(d.pos, d.prediction)],
    "n": [f"{len(metrics)} runs", f"{len(hold):,} rows", f"{len(d):,} rows"],
}, index=["model's reported AUC (mean per-run, single forest)",
          "ensemble AUC (internal holdout)",
          "ensemble AUC (functional screen)"])
display(auc_summary.round(3))
print(f"internal -> external: {auc_summary.AUC.iloc[2] - auc_summary.AUC.iloc[1]:+.3f}")
""")

md("## 3. Performance")

code(r"""
lo, hi = boot_ci(d.pos, d.prediction)
print(f"pooled AUC {roc_auc_score(d.pos, d.prediction):.3f}  95% CI [{lo:.3f}, {hi:.3f}]  n={len(d):,}")
print(f"AUPRC      {average_precision_score(d.pos, d.prediction):.3f}  (base rate {d.pos.mean():.3f})")

un = d[~d.in_train]
lo2, hi2 = boot_ci(un.pos, un.prediction)
print(f"\nexcluding the {int(d.in_train.sum())} rows that overlap training:")
print(f"  pooled AUC {roc_auc_score(un.pos, un.prediction):.3f}  95% CI [{lo2:.3f}, {hi2:.3f}]  n={len(un):,}")
""")

code(r"""
rows = []
for ab in d.epitope_abbrev.unique():
    s = d[d.epitope_abbrev == ab]
    lo, hi = boot_ci(s.pos, s.prediction)
    rows.append({"epitope": ab, "peptide": s.peptide.iloc[0],
                 "train_rows": int(s.n_train_rows.iloc[0]),
                 "n": len(s), "base_rate": round(s.pos.mean(), 3),
                 "AUC": round(roc_auc_score(s.pos, s.prediction), 3),
                 "CI95": f"[{lo:.2f}, {hi:.2f}]",
                 "pae_0_2": round(roc_auc_score(s.pos, -s.model_2_ptm_ft4_pae_0_2), 3)})
per_epitope = pd.DataFrame(rows).sort_values("AUC", ascending=False)
display(per_epitope)
""")

code(r"""
# Does training exposure explain performance? Split by whether the PEPTIDE was trained on.
# Caveat: "in training" is not uniform - GIL/NLV/GLC have ~1,000 balanced rows each, while
# TTD has 49 all-positive rows, so it is nominally trained but has seen no negatives.
for lab, sub in [("peptide in training", d[d.pep_in_train]),
                 ("peptide NOT in training", d[~d.pep_in_train])]:
    lo, hi = boot_ci(sub.pos, sub.prediction)
    print(f"  {lab:24s} n={len(sub):4d}  peptides={sub.peptide.nunique()}  "
          f"AUC={roc_auc_score(sub.pos, sub.prediction):.3f} [{lo:.3f}, {hi:.3f}]")
print("\nYLQPRTFLL is the only fully held-out epitope (0 training rows).")
""")

code(r"""
def summarise(sub, thresholds=(0.3, 0.5, 0.7)):
    y, s = sub.pos, sub.prediction
    out = {"n": len(sub), "n_pos": int(y.sum()), "base_rate": round(y.mean(), 3),
           "auc": roc_auc_score(y, s), "auprc": average_precision_score(y, s)}
    for t in thresholds:
        tn, fp, fn, tp = confusion_matrix(y, (s >= t).astype(int), labels=[0, 1]).ravel()
        out[f"TPR@{t}"] = tp / (tp + fn) if (tp + fn) else np.nan
        out[f"FPR@{t}"] = fp / (fp + tn) if (fp + tn) else np.nan
        out[f"bal@{t}"] = balanced_accuracy_score(y, (s >= t).astype(int))
    return pd.Series(out)

display(pd.DataFrame({"all": summarise(d), "unseen only": summarise(d[~d.in_train])}).T.round(3))
""")

md("## 4. Does the model beat the raw features?")

code(r"""
CANDIDATES = {
    "model (RF ensemble)":        lambda x: x.prediction,
    "-pae_0_2  (MHC<->TCRa)":     lambda x: -x.model_2_ptm_ft4_pae_0_2,
    "-pmhc_tcr_pae":              lambda x: -x.pmhc_tcr_pae,
    "plddt_1   (peptide chain)":  lambda x: x.model_2_ptm_ft4_plddt_1,
    "-pae_1_2  (peptide<->TCRa)": lambda x: -x.model_2_ptm_ft4_pae_1_2,
}
bench = (pd.DataFrame([{"score": n, "AUC": roc_auc_score(d.pos, f(d))}
                       for n, f in CANDIDATES.items()])
           .set_index("score").sort_values("AUC", ascending=False).round(3))
display(bench)
best = bench.index[0]
if best != "model (RF ensemble)":
    print(f"NOTE: '{best}' beats the trained model "
          f"({bench.AUC.iloc[0]:.3f} vs {bench.loc['model (RF ensemble)', 'AUC']:.3f}).")
""")

md("## 5. Plots")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

ax = axes[0]
for lab, sub, col in [("all", d, "#4C72B0"), ("excl. training overlap", d[~d.in_train], "#DD8452")]:
    fpr, tpr, _ = roc_curve(sub.pos, sub.prediction)
    ax.plot(fpr, tpr, lw=2, color=col,
            label=f"{lab} (AUC={roc_auc_score(sub.pos, sub.prediction):.3f}, n={len(sub):,})")
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_title("ROC on the screen")
ax.legend(fontsize=8, loc="lower right")

ax = axes[1]
COLORS = {"GIL": "#4C72B0", "NLV": "#55A868", "GLC": "#8172B3",
          "TTD": "#C44E52", "YLQ": "#DD8452"}
for ab in per_epitope.epitope:
    s = d[d.epitope_abbrev == ab]
    fpr, tpr, _ = roc_curve(s.pos, s.prediction)
    seen = bool(s.pep_in_train.iloc[0])
    ax.plot(fpr, tpr, lw=1.8, color=COLORS.get(ab, "#999"),
            ls="-" if seen else (0, (4, 2)),
            label=f"{ab} {roc_auc_score(s.pos, s.prediction):.3f}"
                  + ("" if seen else "  (held out)"))
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.set_title("By epitope (dashed = not in training)")
ax.legend(fontsize=7.5, loc="lower right")

ax = axes[2]
sns.violinplot(data=d, x="epitope_abbrev", y="prediction", hue="pos",
               order=list(per_epitope.epitope), cut=0, split=True, ax=ax,
               palette={0: "#BBBBBB", 1: "#4C72B0"})
ax.set_xlabel(""); ax.set_ylabel("prediction"); ax.set_title("score by label")
ax.legend(title="binder", fontsize=8)

plt.tight_layout()
plt.savefig("figures/ttd_validation_roc.pdf", bbox_inches="tight")
plt.show()
""")

md("""
## Summary

- `auc_summary` - the model's reported per-run AUC, the ensemble on the internal holdout,
  and the ensemble on this screen, kept apart so they are not confused.
- `per_epitope` - AUC with bootstrap CI per epitope, next to the `-pae_0_2` baseline and
  how many training rows that peptide had.
- `bench` - the model against the best single AF2 column; record whichever wins.
- `screen` / `d` - all 2,034 scored complexes, and the 1,782 with a pos/neg call.

Predictions are written to `dt_out/ttd_validation_predictions.tsv`.
""")

nb={"cells":cells,
    "metadata":{"kernelspec":{"display_name":"cell2tcr","language":"python","name":"cell2tcr"},
                "language_info":{"name":"python","version":"3.10"}},
    "nbformat":4,"nbformat_minor":5}
for c in nb["cells"]:
    s=c["source"]; c["source"]=[l+"\n" for l in s[:-1]]+[s[-1]]
json.dump(nb,open(NB,"w"),indent=1)
print(f"wrote {NB}: {len(cells)} cells")
