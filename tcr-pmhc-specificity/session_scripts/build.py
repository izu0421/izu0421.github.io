import json
nb = json.load(open('10_0_compare_immrep_tcrvb.ipynb'))
old = nb['cells']
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")}
def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")}
cells = [
md("""# Deploy RF ensemble on IMMREP25 + TCRvdb (TCRdock predictions)
Run the `res_af2_v2_lowFNR` RF ensemble on `../tcrdock/dt_out/tcrvdb_immrep/collated_results.tsv` and compare predictions to the original `label` column."""),
code(''.join(old[10]['source'])),  # imports + helpers
code("""model = load_rf_ensemble(prefix = "dt_out/res_af2_v2_lowFNR")
features = model[1]
len(model[0]), len(features)"""),
md("### Load TCRdock results and add `pmhc_tcr_pae`\nSame calculation as TCRdock `add_pmhc_tcr_pae_to_tsvfile.py`."),
code("""df = pd.read_csv("../tcrdock/dt_out/tcrvdb_immrep/collated_results.tsv", sep = "\\t")

def add_pmhc_tcr_pae(results, model_name = "model_2_ptm_ft4"):
    inter_paes = []
    for _, l in results.iterrows():
        cs = l.target_chainseq.split('/')
        num_chains = len(cs)
        assert num_chains in [4, 5]  # mhc class 1 or 2
        pmhc_chains = range(num_chains - 2)
        tcr_chains = range(num_chains - 2, num_chains)
        inter_pae = 0.
        for i in pmhc_chains:
            for j in tcr_chains:
                inter_pae += len(cs[i]) * len(cs[j]) * (l[f'{model_name}_pae_{i}_{j}'] + l[f'{model_name}_pae_{j}_{i}'])
        nres_pmhc = sum(len(cs[x]) for x in pmhc_chains)
        nres_tcr = sum(len(cs[x]) for x in tcr_chains)
        inter_paes.append(inter_pae / (2 * nres_pmhc * nres_tcr))
    results = results.copy()
    results['model_name'] = model_name
    results['pmhc_tcr_pae'] = inter_paes
    return results

df = add_pmhc_tcr_pae(df)
print(df.shape)
print(df[features].isna().sum().sum(), "missing feature values")
pd.crosstab(df['sources'], df['label'])"""),
md("### Predict"),
code("""p, yhat, probas = predict_with_ensemble(ensemble = model, features = features, df_new = df)
df['prediction'] = p
df['prediction_yhat'] = yhat
df.to_csv("dt_out/tcrvdb_immrep_w_pae_w_prediction.tsv", sep = "\\t", index = None)"""),
md("### Compare with original labels"),
code("""from sklearn.metrics import confusion_matrix, average_precision_score

def summarise(d):
    y, s = d['label'], d['prediction']
    out = {"n": len(d), "n_pos": int(y.sum()), "n_neg": int((y == 0).sum())}
    if y.nunique() == 2:
        out["auc"] = roc_auc_score(y, s)
        out["auprc"] = average_precision_score(y, s)
    for thr in [0.218, 0.436, 0.5]:
        yh = (s >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yh, labels = [0, 1]).ravel()
        out[f"acc@{thr}"] = (tp + tn) / len(d)
        out[f"TPR@{thr}"] = tp / (tp + fn) if (tp + fn) else np.nan
        out[f"FPR@{thr}"] = fp / (fp + tn) if (fp + tn) else np.nan
    return pd.Series(out)

overall = summarise(df).rename("all")
by_source = df.groupby("sources").apply(summarise)
pd.concat([overall.to_frame().T, by_source]).round(3)"""),
code("""pd.crosstab(df['label'], df['prediction_yhat'], rownames = ['label'], colnames = ['RF yhat (p>=0.5)'])"""),
code("""by_pep = df.groupby(["sources", "mhc_peptide"]).apply(summarise)
by_pep.round(3).sort_values("n", ascending = False)"""),
md("### Plots"),
code("""plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

fig, axes = plt.subplots(1, 2, figsize = (7, 3.5))

ax = axes[0]
for name, d in [("all", df)] + list(df.groupby("sources")):
    if d['label'].nunique() < 2:
        continue
    fpr, tpr, _ = roc_curve(d['label'], d['prediction'])
    ax.plot(fpr, tpr, label = f"{name} (AUC={roc_auc_score(d['label'], d['prediction']):.3f})")
ax.plot([0, 1], [0, 1], color = "grey", linestyle = "--", linewidth = 1)
ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize = 7)

ax = axes[1]
sns.boxplot(data = df, x = "sources", y = "prediction", hue = "label", ax = ax)
ax.axhline(0.218, color = "black", linestyle = "--", linewidth = 1)
ax.axhline(0.436, color = "black", linestyle = "--", linewidth = 1)

plt.tight_layout()
plt.savefig("figures/tcrvdb_immrep_rf_prediction.pdf", format = "pdf")
plt.show()"""),
]
nb['cells'] = cells
json.dump(nb, open('10_0_compare_immrep_tcrvb.ipynb', 'w'), indent = 1)
