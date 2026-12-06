import json, shutil
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
NB="4_6_deploy_tcrvdb.ipynb"
shutil.copy(NB,f"{SP}/4_6_backup.ipynb")
nb=json.load(open(NB)); old=nb["cells"]
def C(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n")}
def M(s): return {"cell_type":"markdown","metadata":{},"source":s.strip("\n")}

cells=[
M("""
# Deploy the v3 RF ensemble on TCRvdb (external test)

Model: **`dt_out/res_af2_v3_beam_immrep`** (trained in `2_6_RF_models_v3.ipynb` on real BEAM
+ IMMREP25, AF2 features only, no in-silico negatives).

**Read the two sources differently.** They are not both held-out any more:

| source | n | status for this model |
|---|---|---|
| **tcrvdb** | 636 | **EXTERNAL** - never in training. This is the real test. |
| immrep25 | 2,000 | **IN TRAINING** - reported only as a sanity check, not as validation. |

Within tcrvdb the two peptides also differ: `GLCTLVAML` appears in the BEAM training data
(different rows, same epitope) while `YLQPRTFLL` does not appear anywhere in training, so
**YLQPRTFLL is the only fully unseen-epitope result here**.
"""),
C("".join(old[1]["source"])),
C('''
MODEL_PREFIX = "dt_out/res_af2_v3_beam_immrep"
model = load_rf_ensemble(prefix=MODEL_PREFIX)
features = model[1]
print(f"{MODEL_PREFIX}: {len(model[0])} models, {len(features)} features")
'''),
M("### Load TCRdock results and add `pmhc_tcr_pae`\nSame calculation as TCRdock `add_pmhc_tcr_pae_to_tsvfile.py`."),
C("".join(old[4]["source"])),
M("### Predict"),
C('''
p, yhat, probas = predict_with_ensemble(ensemble=model, features=features, df_new=df)
df["prediction"] = p
df["prediction_yhat"] = yhat
df["in_training"] = df["sources"].eq("immrep25")      # immrep25 rows were trained on
df.to_csv("dt_out/tcrvdb_immrep_w_pae_w_prediction_v3.tsv", sep="\\t", index=None)
print("wrote dt_out/tcrvdb_immrep_w_pae_w_prediction_v3.tsv")
'''),
M("### Results — TCRvdb is the external test; immrep25 is in-training"),
C('''
from sklearn.metrics import confusion_matrix, average_precision_score

def summarise(d):
    y, s = d["label"], d["prediction"]
    out = {"n": len(d), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum())}
    if y.nunique() == 2:
        out["auc"] = roc_auc_score(y, s)
        out["auprc"] = average_precision_score(y, s)
    for thr in (0.218, 0.5):
        yh = (s >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
        out[f"acc@{thr}"] = (tp + tn) / len(d)
        out[f"TPR@{thr}"] = tp / (tp + fn) if (tp + fn) else np.nan
        out[f"FPR@{thr}"] = fp / (fp + tn) if (fp + tn) else np.nan
    return pd.Series(out)

ext = df[df.sources == "tcrvdb"]
print("=== EXTERNAL TEST: TCRvdb ===")
print(summarise(ext).round(3).to_string())
print("\\nper peptide:")
print(ext.groupby("peptide").apply(summarise, include_groups=False).round(3).to_string())
'''),
C('''
# per-peptide AUC across BOTH sources, flagged by whether the model was trained on them
rows = []
for (src, pep), g in df.groupby(["sources", "peptide"]):
    if g.label.nunique() < 2:
        continue
    rows.append({"source": src, "peptide": pep, "n": len(g),
                 "in_training": src == "immrep25",
                 "auc": roc_auc_score(g.label, g.prediction)})
per_pep = pd.DataFrame(rows).sort_values("auc", ascending=False)
print(per_pep.round(3).to_string(index=False))
print("\\nmean within-peptide AUC by source:")
print(per_pep.groupby("source").auc.agg(["mean", "std", "count"]).round(3).to_string())
'''),
C('''
# Does the trained model beat the best single raw feature? (the baseline to beat)
print("model vs single-feature baselines, within each TCRvdb peptide:\\n")
print(f"{'peptide':12s} {'model':>7s} {'-pae_0_2':>9s} {'-pmhc_tcr_pae':>14s}")
for pep, g in ext.groupby("peptide"):
    print(f"{pep:12s} {roc_auc_score(g.label, g.prediction):7.3f} "
          f"{roc_auc_score(g.label, -g.model_2_ptm_ft4_pae_0_2):9.3f} "
          f"{roc_auc_score(g.label, -g.pmhc_tcr_pae):14.3f}")
'''),
C('''pd.crosstab(ext["label"], ext["prediction_yhat"],
            rownames=["label"], colnames=["RF yhat (p>=0.5)"])'''),
M("### Plots"),
C('''
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))

ax = axes[0]
for name, d in [("tcrvdb (external)", ext)] + [(f"{p} (external)", g) for p, g in ext.groupby("peptide")]:
    if d["label"].nunique() < 2:
        continue
    fpr, tpr, _ = roc_curve(d["label"], d["prediction"])
    ax.plot(fpr, tpr, label=f"{name} AUC={roc_auc_score(d['label'], d['prediction']):.3f}")
ax.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=1)
ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=7)
ax.set_title("TCRvdb (external)")

ax = axes[1]
sns.boxplot(data=df, x="sources", y="prediction", hue="label", ax=ax)
ax.axhline(0.5, color="black", linestyle="--", linewidth=1)
ax.set_title("immrep25 = in training, tcrvdb = external", fontsize=9)

plt.tight_layout()
plt.savefig("figures/tcrvdb_v3_prediction.pdf", format="pdf")
plt.show()
'''),
]
nb["cells"]=cells
json.dump(nb,open(NB,"w"),indent=1)
print(f"wrote {NB}: {len(cells)} cells")
