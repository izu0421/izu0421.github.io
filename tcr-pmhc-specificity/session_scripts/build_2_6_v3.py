import json, shutil
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
NB="2_6_RF_models_v3.ipynb"
shutil.copy(NB,f"{SP}/2_6_RF_models_v3_backup.ipynb")
nb=json.load(open(NB)); old=nb["cells"]
def C(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n")}
def M(s): return {"cell_type":"markdown","metadata":{},"source":s.strip("\n")}

FEATS = '''FEATURES = [
    "pmhc_tcr_pae", "model_2_ptm_ft4_plddt", "model_2_ptm_ft4_pae",
    "model_2_ptm_ft4_plddt_0", "model_2_ptm_ft4_pae_0_0", "model_2_ptm_ft4_pae_0_1",
    "model_2_ptm_ft4_pae_0_2", "model_2_ptm_ft4_pae_0_3",
    "model_2_ptm_ft4_plddt_1", "model_2_ptm_ft4_pae_1_0", "model_2_ptm_ft4_pae_1_1",
    "model_2_ptm_ft4_pae_1_2", "model_2_ptm_ft4_pae_1_3",
    "model_2_ptm_ft4_plddt_2", "model_2_ptm_ft4_pae_2_0", "model_2_ptm_ft4_pae_2_1",
    "model_2_ptm_ft4_pae_2_2", "model_2_ptm_ft4_pae_2_3",
    "model_2_ptm_ft4_plddt_3", "model_2_ptm_ft4_pae_3_0", "model_2_ptm_ft4_pae_3_1",
    "model_2_ptm_ft4_pae_3_2", "model_2_ptm_ft4_pae_3_3",
]'''

cells=[
M("""
# v3 RF training - real BEAM + IMMREP25, AF2 features only

Retrained after benchmarking on IMMREP25/TCRvdb. Three deliberate changes from
`res_af2_v2_lowFNR`:

1. **IMMREP25 added** (2,000 rows, 20 peptides, each exactly 100 rows at a 50/50 binder
   rate). Balanced peptides give the model no per-peptide binder rate to memorise.
2. **In-silico negatives dropped.** The `peptide` / `MHC` / `randomized` decoys are four
   fixed swaps built from the same 335 binder complexes (two of them are single peptides,
   `YLDAYNMMI` and `YNSHRACYS`, that are 100% negative). They teach "is this a plausible
   pMHC", not "does this TCR bind". Including them **inverted** the unseen test peptide
   YLQPRTFLL (AUC 0.331 with them, 0.659 without) - see benchmarking in `10_0`.
3. **AF2 features only.** PyRosetta and interface-bond counts were tested and added
   nothing (+0.015 and not significant), while requiring structure parsing.

Split: random 80/20 stratified on the label, as before.

Measured performance of this configuration:

| evaluation | AUC |
|---|---|
| internal held-out 20%, pooled | 0.870 |
| internal, scored within peptide | 0.654 (BEAM 0.753 / IMMREP25 0.536) |
| **external TCRvdb (never trained on), pooled** | **0.679** |
| external TCRvdb, within peptide | 0.684 |

Caveats to carry with any of these numbers:
- The pooled 0.870 is inflated by peptide identity - most structural features are largely
  a peptide fingerprint, and peptides differ hugely in binder rate. Quote the
  within-peptide figure for anything but a like-for-like comparison with the old model.
- On a **new epitope** (peptide-grouped CV) this model is ~0.51, i.e. chance. It ranks
  TCRs against epitopes it has seen; it does not generalise to unseen epitopes.
- A single raw feature, `-model_2_ptm_ft4_pae_0_2`, scores 0.808 within peptide on TCRvdb
  versus this model's 0.684. The model does not yet beat that baseline.
"""),
C("".join(old[1]["source"])),
M("## 1. Build the training pool: real BEAM + IMMREP25"),
C('''
# ---- real BEAM only: binder / negative_binder, NO in-silico decoys ----
beam = pd.read_csv("dt/combined_BEAM_with_inSilicoNegatives_w_HIV_CMV_HPV.csv", low_memory=False)
print("BEAM file:", len(beam), "rows |", beam["type"].value_counts(dropna=False).to_dict())
beam = beam[beam["type"].isin(["binder", "negative_binder"])].copy()
beam["positive"] = beam["positive"].astype(int)
beam["peptide"]  = beam["peptide"].astype(str)
beam["source"]   = "BEAM"
print(f"-> real BEAM kept: {len(beam)} rows, {beam.peptide.nunique()} peptides, "
      f"binder rate {beam.positive.mean():.3f}")
''' ),
C('''
# ---- IMMREP25, from the TCRdock run. pmhc_tcr_pae is not in collated_results.tsv,
# so compute it here exactly as TCRdock's add_pmhc_tcr_pae_to_tsvfile.py does. ----
imm = pd.read_csv("../tcrdock/dt_out/tcrvdb_immrep/collated_results.tsv", sep="\\t")

def add_pmhc_tcr_pae(results, model_name="model_2_ptm_ft4"):
    inter_paes = []
    for _, l in results.iterrows():
        cs = l.target_chainseq.split("/")
        n = len(cs)
        assert n in (4, 5)                      # MHC class I or II
        pmhc, tcr = range(n - 2), range(n - 2, n)
        tot = 0.0
        for i in pmhc:
            for j in tcr:
                tot += len(cs[i]) * len(cs[j]) * (
                    l[f"{model_name}_pae_{i}_{j}"] + l[f"{model_name}_pae_{j}_{i}"])
        nres_p = sum(len(cs[x]) for x in pmhc)
        nres_t = sum(len(cs[x]) for x in tcr)
        inter_paes.append(tot / (2 * nres_p * nres_t))
    results = results.copy()
    results["model_name"] = model_name
    results["pmhc_tcr_pae"] = inter_paes
    return results

imm = add_pmhc_tcr_pae(imm)
imm_train = imm[imm["sources"] == "immrep25"].copy()
imm_train["positive"] = imm_train["label"].astype(int)
imm_train["peptide"]  = imm_train["peptide"].astype(str)
imm_train["source"]   = "immrep25"
print(f"IMMREP25: {len(imm_train)} rows, {imm_train.peptide.nunique()} peptides, "
      f"binder rate {imm_train.positive.mean():.3f}")

# TCRvdb is held back entirely - it is the external test set (see 4_6_deploy_tcrvdb.ipynb)
tcrvdb = imm[imm["sources"] == "tcrvdb"].copy()
tcrvdb["positive"] = tcrvdb["label"].astype(int)
print(f"TCRvdb held out: {len(tcrvdb)} rows, {tcrvdb.peptide.nunique()} peptides")
'''),
C(FEATS + '''

keep = FEATURES + ["positive", "peptide", "source"]
df_full = pd.concat([beam[keep], imm_train[keep]], ignore_index=True)

assert df_full[FEATURES].isna().sum().sum() == 0, "NaN in features"
print(f"TRAINING POOL: {len(df_full)} rows, {df_full.peptide.nunique()} peptides, "
      f"{len(FEATURES)} features")
print("  ", df_full.source.value_counts().to_dict())
df_full.groupby("source").positive.agg(["size", "mean"]).round(3)
'''),
M("""
## 2. Train

`n_runs=25` with `n_estimators=500`, rather than the old 100 x 2000. The previous ensemble
produced a **30 GB** `.joblib` that took ~15 min just to load; this one is roughly 2 GB and
performs the same (the ensemble averages out long before 100 members).
"""),
C('''
res_af2_v3 = train_rf_ensemble_auc(
    df_full,
    FEATURES,
    label_col="positive",
    n_runs=25,
    test_size=0.2,
    rf_params=dict(n_estimators=500),
    plot=True,
)
print(f"\\nmean AUC {res_af2_v3.mean_auc:.3f} +- {res_af2_v3.std_auc:.3f}")
res_af2_v3.metrics.head()
'''),
C('''
# pooled AUC hides the peptide confound - also score within each peptide
from sklearn.model_selection import train_test_split as _tts

X, y = df_full[FEATURES], df_full["positive"]
_, te_idx = _tts(np.arange(len(df_full)), test_size=0.2, random_state=0, stratify=y)
te = df_full.iloc[te_idx]
proba = np.vstack([m.predict_proba(te[FEATURES])[:, 1] for m in res_af2_v3.models]).mean(axis=0)
d = te.assign(p=proba)

def within_peptide_auc(frame, src=None, min_n=20):
    g = frame if src is None else frame[frame.source == src]
    a = [roc_auc_score(x.positive, x.p) for _, x in g.groupby("peptide")
         if x.positive.nunique() == 2 and len(x) >= min_n]
    return float(np.mean(a)) if a else float("nan")

print(f"held-out 20%  pooled AUC      {roc_auc_score(d.positive, d.p):.3f}")
print(f"              within peptide  {within_peptide_auc(d):.3f}")
print(f"                 BEAM         {within_peptide_auc(d, 'BEAM'):.3f}")
print(f"                 IMMREP25     {within_peptide_auc(d, 'immrep25'):.3f}")
'''),
M("## 3. Save"),
C("".join(old[12]["source"])),
C('''
OUT_PREFIX = "dt_out/res_af2_v3_beam_immrep"
save_rf_ensemble(res_af2_v3, features=FEATURES, out_prefix=OUT_PREFIX)
print("saved:", OUT_PREFIX)
!ls -lh {OUT_PREFIX}.joblib
'''),
M("""
## 4. External check: TCRvdb

TCRvdb was never in the training pool. `4_6_deploy_tcrvdb.ipynb` does this properly with
per-peptide breakdown; this is just a sanity check that the saved model behaves.
"""),
C('''
proba_tv = np.vstack([m.predict_proba(tcrvdb[FEATURES])[:, 1]
                      for m in res_af2_v3.models]).mean(axis=0)
t = tcrvdb.assign(p=proba_tv)
print(f"TCRvdb pooled AUC         {roc_auc_score(t.positive, t.p):.3f}")
for pep, g in t.groupby("peptide"):
    seen = "seen in BEAM" if pep in set(beam.peptide) else "UNSEEN"
    print(f"   {pep:11s} n={len(g):3d}  AUC={roc_auc_score(g.positive, g.p):.3f}   ({seen})")
'''),
C("!date"),
]
nb["cells"]=cells
json.dump(nb,open(NB,"w"),indent=1)
print(f"wrote {NB}: {len(cells)} cells")
