import json
from pathlib import Path
NB = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/1_0_pae_vs_af2_features.ipynb")
nb = json.loads(NB.read_text())
def C(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n")}
def M(s): return {"cell_type":"markdown","metadata":{},"source":s.strip("\n")}

# drop the old trailing summary; a new one goes at the end
if "## Summary" in "".join(nb["cells"][-1]["source"]):
    nb["cells"] = nb["cells"][:-1]

nb["cells"] += [
M("""
---

# Part 2 — Which type of model?

Eleven classifiers on the **same full pool** and the same 23 AF2 features, scored by
5-fold stratified cross-validation. Preprocessing (impute + scale, where the model needs
it) is fitted inside each fold, so nothing leaks across the split.

Two departures from the earlier version of this comparison, both deliberate:

**`class_weight="balanced"`, not `{0: 1, 1: 10}`.** The pool is 26% positive, so a 10×
weight over-corrects; `balanced` is what the deployed model uses, which keeps this
comparison aligned with it.

**Two AUC columns are added.** The seven threshold metrics are all computed at a 0.5 cut
on pooled data, which on this dataset rewards recognising which peptide a row belongs to.
`AUC` and `AUC (within pep)` are threshold-free, and the within-peptide one is the honest
figure — expect the two to differ by roughly 0.2.
"""),
C('''
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                              AdaBoostClassifier, ExtraTreesClassifier)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             balanced_accuracy_score, confusion_matrix, roc_auc_score)

CW = "balanced"
MODELS = {
    "Random Forest":       RandomForestClassifier(n_estimators=300, random_state=1,
                                                  class_weight=CW, n_jobs=-1),
    "Extra Trees":         ExtraTreesClassifier(n_estimators=300, random_state=1,
                                                class_weight=CW, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(random_state=1),
    "AdaBoost":            AdaBoostClassifier(random_state=1),
    "Decision Tree":       DecisionTreeClassifier(random_state=1, class_weight=CW),
    "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight=CW),
    "SVM":                 SVC(random_state=1, class_weight=CW),       # decision_function
    "Naive Bayes":         GaussianNB(),
    "Linear Discriminant Analysis":    LinearDiscriminantAnalysis(),
    "Quadratic Discriminant Analysis": QuadraticDiscriminantAnalysis(),
}
NEEDS_SCALING = {"Logistic Regression", "SVM", "K-Nearest Neighbors",
                 "Linear Discriminant Analysis", "Quadratic Discriminant Analysis"}

FEATURES = PAE_ONLY + AF2_COMPONENTS          # the 23 the deployed model uses
X, y = df[FEATURES], df["positive"].astype(int)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print(f"{len(MODELS)} models | {len(X):,} rows | {len(FEATURES)} features | 5-fold CV")
'''),
C('''
def _wrap(name, est):
    steps = [("impute", SimpleImputer(strategy="median"))]
    if name in NEEDS_SCALING:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", est))
    return Pipeline(steps)

def within_pep(frame, min_n=20):
    a = [roc_auc_score(g.positive, g.score) for _, g in frame.groupby("peptide")
         if g.positive.nunique() == 2 and len(g) >= min_n]
    return float(np.mean(a)) if a else np.nan

rows = []
for name, est in MODELS.items():
    pipe = _wrap(name, est)
    yhat = cross_val_predict(pipe, X, y, cv=cv, n_jobs=1)              # out-of-fold labels
    try:                                                                # out-of-fold scores
        score = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=1)[:, 1]
    except AttributeError:
        score = cross_val_predict(pipe, X, y, cv=cv, method="decision_function", n_jobs=1)

    tn, fp, fn, tp = confusion_matrix(y, yhat).ravel()
    oof = df.assign(score=score)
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
        "AUC (within pep)":  within_pep(oof),
    })
    print(f"  {name:34s} bal-acc {rows[-1]['Balanced accuracy']:.3f}  "
          f"AUC {rows[-1]['AUC']:.3f}  within-pep {rows[-1]['AUC (within pep)']:.3f}")

bench = (pd.DataFrame(rows).set_index("model")
           .sort_values("Balanced accuracy", ascending=False))
bench.round(3)
'''),
M("""
### The heatmap

One detail worth knowing about how the colour works. Five of these columns are
*higher is better* and two (**FPR**, **FNR**) are *lower is better*. Putting all seven on
one ramp — as the original version of this figure did — makes a good FPR of 0.02 render
in the same colour as a terrible recall of 0.02.

So the cells are **coloured by goodness** (FPR and FNR use `1 − value`) while the printed
number is the metric itself. Dark red is good in every column; the numbers are unchanged.
"""),
C('''
METRIC_COLS = ["Accuracy", "Precision", "Recall", "F1", "FPR", "FNR",
               "Balanced accuracy", "AUC", "AUC (within pep)"]
LOWER_IS_BETTER = {"FPR", "FNR"}

vals = bench[METRIC_COLS]
goodness = vals.copy()
for c in LOWER_IS_BETTER:
    goodness[c] = 1 - goodness[c]

fig, ax = plt.subplots(figsize=(9.2, 5.6))
sns.heatmap(goodness, annot=vals, fmt=".2f", cmap="RdBu_r", vmin=0, vmax=1,
            linewidths=0.6, linecolor="white", ax=ax,
            annot_kws={"size": 9},
            cbar_kws={"label": "goodness (FPR/FNR inverted)", "shrink": 0.7})
ax.set_title("Model performance metrics", fontsize=13, pad=12)
ax.set_xlabel(""); ax.set_ylabel("")
ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=9.5)
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9.5)

# box the model the pipeline uses
if "Random Forest" in bench.index:
    r = list(bench.index).index("Random Forest")
    ax.add_patch(plt.Rectangle((-0.02, r), len(METRIC_COLS), 1, fill=False,
                               edgecolor="black", lw=2, clip_on=False))
    ax.get_yticklabels()[r].set_fontweight("bold")

plt.tight_layout()
plt.savefig("figures/model_type_comparison_heatmap.pdf", bbox_inches="tight")
plt.show()
'''),
C('''
# ranked two ways - the threshold metric the figure sorts by, and the honest AUC
cmp = bench[["Balanced accuracy", "AUC", "AUC (within pep)"]].copy()
cmp["rank_balacc"] = cmp["Balanced accuracy"].rank(ascending=False).astype(int)
cmp["rank_within"] = cmp["AUC (within pep)"].rank(ascending=False).astype(int)
print("does the ranking survive a switch to within-peptide AUC?\\n")
print(cmp.sort_values("AUC (within pep)", ascending=False).round(3).to_string())
print(f"\\nSpearman(balanced accuracy, within-peptide AUC) = "
      f"{cmp['Balanced accuracy'].corr(cmp['AUC (within pep)'], method='spearman'):+.3f}")
'''),
M("""
## Summary

**Part 1** — `res` / `stats_all`: `pmhc_tcr_pae` on its own against the 22 component AF2
features and against all 23, over 50 paired splits.

**Part 2** — `bench`: eleven model types on the same pool and features, 5-fold CV, with
the heatmap in `figures/model_type_comparison_heatmap.pdf`.

Read the **within-peptide** columns throughout. The pooled figures are reported alongside
only so the size of the peptide-identity confound stays visible, and the last cell checks
whether the model ranking even survives the switch between the two.

No weights are saved here — this notebook only compares. The deployed model is trained
and saved in `2_0_RF_models_v3.ipynb`.
"""),
]
NB.write_text(json.dumps(nb, indent=1))
print(f"appended model comparison: {len(nb['cells'])} cells total")
