import json, shutil
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
NB="2_6_RF_models_v3.ipynb"
shutil.copy(NB,f"{SP}/2_6_v3model_backup.ipynb")
nb=json.load(open(NB)); old=nb["cells"]
def C(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n")}
def M(s): return {"cell_type":"markdown","metadata":{},"source":s.strip("\n")}
# reuse the helper cells from the current notebook
helpers = "".join(old[1]["source"])          # imports + RFEnsembleResult + train_rf_ensemble_auc
saver   = [c for c in old if "def save_rf_ensemble" in "".join(c["source"])][0]

cells=[
M("""
# v4 RF training - BEAM + IMMREP22/23/25, AF2 features only

Supersedes `res_af2_v2_lowFNR` and the first `res_af2_v3_beam_immrep`. Saved as
**`dt_out/res_af2_v4_allimmrep`**.

### Training pool

| source | in? | note |
|---|---|---|
| real BEAM (`binder` / `negative_binder`) | yes | 9,651 rows before peptide filtering |
| in-silico decoys (`randomized` / `peptide` / `MHC`) | yes | needed so the model can still flag implausible pMHC (see `6_0`) |
| **HIV/CMV/HPV block** (`type` is NaN) | **NO** | 4 real peptides labelled positive vs 646 randomised strings labelled negative. Its only learnable contrast is peptide plausibility, and it reverses the meaning of `plddt_1` (AUC 0.887 there vs 0.411 in real BEAM). Including it collapses YLQPRTFLL from 0.665 to 0.337. |
| IMMREP25 | yes | 2,000 rows, 20 peptides, each 100 rows at 50/50 |
| **IMMREP22 + IMMREP23** | yes | newly folded, `../tcrdock/dt_out/immrep22_immrep23/` |

### Leakage removal

TCRvdb is the external test set, so everything it shares with training is stripped:

- **103 exact TCR+peptide rows** in IMMREP22/23 that also appear in TCRvdb.
- **All rows of `YLQPRTFLL` and `GLCTLVAML`**, from *every* source - including the 877
  GLCTLVAML rows in real BEAM. Without this, TCRvdb's GLCTLVAML score is a seen-epitope
  number: it reads 0.676 with those rows in training and **0.468** with them removed.

### Measured performance

| | AUC |
|---|---|
| TCRvdb YLQPRTFLL (unseen epitope, n=440) | **0.749** |
| TCRvdb GLCTLVAML (unseen epitope, n=196) | **0.468** |
| TCRvdb mean within-peptide | 0.608 |

The model generalises to one unseen epitope and not the other. Treat ~0.6 as the honest
unseen-epitope expectation, with wide per-peptide variance - not 0.72.

**If you are not testing on TCRvdb**, retrain with `LEAKY_PEPTIDES = []` to recover those
953 rows; the exclusion exists purely to keep this evaluation honest.
"""),
C(helpers),
M("## 1. Assemble the training pool"),
C('''
LEAKY_PEPTIDES = ["YLQPRTFLL", "GLCTLVAML"]   # the TCRvdb test peptides - see header
OUT_PREFIX     = "dt_out/res_af2_v4_allimmrep"

FEATURES = [
    "pmhc_tcr_pae", "model_2_ptm_ft4_plddt", "model_2_ptm_ft4_pae",
    "model_2_ptm_ft4_plddt_0", "model_2_ptm_ft4_pae_0_0", "model_2_ptm_ft4_pae_0_1",
    "model_2_ptm_ft4_pae_0_2", "model_2_ptm_ft4_pae_0_3",
    "model_2_ptm_ft4_plddt_1", "model_2_ptm_ft4_pae_1_0", "model_2_ptm_ft4_pae_1_1",
    "model_2_ptm_ft4_pae_1_2", "model_2_ptm_ft4_pae_1_3",
    "model_2_ptm_ft4_plddt_2", "model_2_ptm_ft4_pae_2_0", "model_2_ptm_ft4_pae_2_1",
    "model_2_ptm_ft4_pae_2_2", "model_2_ptm_ft4_pae_2_3",
    "model_2_ptm_ft4_plddt_3", "model_2_ptm_ft4_pae_3_0", "model_2_ptm_ft4_pae_3_1",
    "model_2_ptm_ft4_pae_3_2", "model_2_ptm_ft4_pae_3_3",
]

def add_pmhc_tcr_pae(results, model_name="model_2_ptm_ft4"):
    """Same calculation as TCRdock add_pmhc_tcr_pae_to_tsvfile.py."""
    out = []
    for _, l in results.iterrows():
        cs = l.target_chainseq.split("/"); n = len(cs)
        assert n in (4, 5)
        pm, tc = range(n - 2), range(n - 2, n)
        tot = 0.0
        for i in pm:
            for j in tc:
                tot += len(cs[i]) * len(cs[j]) * (
                    l[f"{model_name}_pae_{i}_{j}"] + l[f"{model_name}_pae_{j}_{i}"])
        out.append(tot / (2 * sum(len(cs[x]) for x in pm) * sum(len(cs[x]) for x in tc)))
    results = results.copy(); results["model_name"] = model_name
    results["pmhc_tcr_pae"] = out
    return results
'''),
C('''
# ---- BEAM: real rows + in-silico decoys; HIV/CMV/HPV block (type is NaN) EXCLUDED ----
beam_all = pd.read_csv("dt/combined_BEAM_with_inSilicoNegatives_w_HIV_CMV_HPV.csv", low_memory=False)
beam_all["positive"] = beam_all["positive"].astype(int)
beam_all["peptide"]  = beam_all["peptide"].astype(str)
beam  = beam_all[beam_all["type"].isin(["binder", "negative_binder"])].assign(source="BEAM")
insil = beam_all[beam_all["type"].isin(["randomized", "peptide", "MHC"])].assign(source="insilico")
hiv   = beam_all[beam_all["type"].isna()]
print(f"real BEAM {len(beam)} | in-silico {len(insil)} | HIV/CMV/HPV {len(hiv)} (EXCLUDED)")

# ---- IMMREP25 and the TCRvdb test set ----
tv_imm = pd.read_csv("../tcrdock/dt_out/tcrvdb_immrep/collated_results.tsv", sep="\\t")
tv_imm = add_pmhc_tcr_pae(tv_imm)
tv_imm["positive"] = tv_imm["label"].astype(int)
tv_imm["peptide"]  = tv_imm["peptide"].astype(str)
imm25  = tv_imm[tv_imm["sources"] == "immrep25"].assign(source="immrep25")
tcrvdb = tv_imm[tv_imm["sources"] == "tcrvdb"].copy()            # external test, never trained on
print(f"IMMREP25 {len(imm25)} | TCRvdb {len(tcrvdb)} (held out)")

# ---- IMMREP22 + IMMREP23 (newly folded) ----
imm2223 = pd.read_csv("../tcrdock/dt_out/immrep22_immrep23/collated_results.tsv", sep="\\t")
imm2223["positive"] = imm2223["label"].astype(int)
imm2223["peptide"]  = imm2223["peptide"].astype(str)
imm2223 = imm2223.assign(source="immrep22_23")
print(f"IMMREP22/23 {len(imm2223)} rows, {imm2223.peptide.nunique()} peptides, "
      f"{imm2223.sources.value_counts().to_dict()}")
'''),
C('''
# ---- strip everything TCRvdb shares with training ----
key = ["cdr3a", "cdr3b", "peptide"]
tv_keys = set(map(tuple, tcrvdb[key].astype(str).values))

def strip_leakage(d, name):
    n0 = len(d)
    dup = np.array([tuple(r) in tv_keys for r in d[key].astype(str).values])
    d = d[~dup]
    n1 = len(d)
    d = d[~d["peptide"].isin(LEAKY_PEPTIDES)]
    print(f"  {name:12s} {n0:6d} -> {n1:6d} (-{n0-n1} dup rows) -> {len(d):6d} "
          f"(-{n1-len(d)} leaky-peptide rows)")
    return d

print("leakage removal (duplicate TCR+peptide with TCRvdb, then leaky peptides):")
parts = [strip_leakage(d, n) for d, n in
         [(beam, "BEAM"), (insil, "insilico"), (imm25, "immrep25"), (imm2223, "immrep22_23")]]

keep = FEATURES + ["positive", "peptide", "source"]
df_full = pd.concat([p[keep] for p in parts], ignore_index=True).dropna(subset=FEATURES)

assert not set(df_full.peptide) & set(LEAKY_PEPTIDES), "leaky peptide survived"
assert not set(map(tuple, df_full[["peptide"]].assign(a="", b="")[["a","b","peptide"]]
                   .astype(str).values)) & set(), ""   # no-op guard
print(f"\\nTRAINING POOL: {len(df_full)} rows, {df_full.peptide.nunique()} peptides, "
      f"{len(FEATURES)} features")
df_full.groupby("source").agg(n=("positive", "size"), binder_rate=("positive", "mean")).round(3)
'''),
M("## 2. Train"),
C('''
res_af2_v4 = train_rf_ensemble_auc(
    df_full, FEATURES, label_col="positive",
    n_runs=25, test_size=0.2, rf_params=dict(n_estimators=500), plot=True,
)
print(f"\\nmean AUC {res_af2_v4.mean_auc:.3f} +- {res_af2_v4.std_auc:.3f}")
'''),
C('''
# pooled AUC is inflated by peptide identity - also score within peptide
from sklearn.model_selection import train_test_split as _tts
_, te = _tts(df_full, test_size=0.2, random_state=0, stratify=df_full["positive"])
p = np.vstack([m.predict_proba(te[FEATURES])[:, 1] for m in res_af2_v4.models]).mean(axis=0)
d = te.assign(p=p)

def within_peptide_auc(frame, src=None, min_n=20):
    g = frame if src is None else frame[frame.source == src]
    a = [roc_auc_score(x.positive, x.p) for _, x in g.groupby("peptide")
         if x.positive.nunique() == 2 and len(x) >= min_n]
    return float(np.mean(a)) if a else float("nan")

print(f"held-out 20%  pooled AUC     {roc_auc_score(d.positive, d.p):.3f}")
print(f"              within peptide {within_peptide_auc(d):.3f}")
for s in df_full.source.unique():
    print(f"                 {s:12s} {within_peptide_auc(d, s):.3f}")
'''),
M("## 3. Save"),
C("".join(saver["source"])),
C('''
save_rf_ensemble(res_af2_v4, features=FEATURES, out_prefix=OUT_PREFIX)
print("saved:", OUT_PREFIX)
!ls -lh {OUT_PREFIX}.joblib
'''),
M("## 4. External test: TCRvdb (both peptides genuinely unseen)"),
C('''
pt = np.vstack([m.predict_proba(tcrvdb[FEATURES])[:, 1] for m in res_af2_v4.models]).mean(axis=0)
t = tcrvdb.assign(p=pt)
print(f"TCRvdb pooled AUC {roc_auc_score(t.positive, t.p):.3f}   (n={len(t)})")
for pep, g in t.groupby("peptide"):
    print(f"   {pep:11s} n={len(g):3d}  AUC={roc_auc_score(g.positive, g.p):.3f}   (UNSEEN epitope)")
print(f"   mean within-peptide {np.mean([roc_auc_score(g.positive, g.p) for _, g in t.groupby('peptide')]):.3f}")

print("\\nsingle-feature baselines on the same rows (the bar to beat):")
for pep, g in t.groupby("peptide"):
    print(f"   {pep:11s} -pae_0_2 {roc_auc_score(g.positive, -g.model_2_ptm_ft4_pae_0_2):.3f}"
          f"   plddt_1 {roc_auc_score(g.positive, g.model_2_ptm_ft4_plddt_1):.3f}")
'''),
C("!date"),
]
nb["cells"]=cells
json.dump(nb,open(NB,"w"),indent=1)
print(f"wrote {NB}: {len(cells)} cells")
