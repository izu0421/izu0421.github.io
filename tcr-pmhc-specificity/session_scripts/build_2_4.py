import json, re
NB = "2_4_atlas_sarscov2_prediction.ipynb"
cells = []
def md(s):   cells.append({"cell_type":"markdown","metadata":{},"source":s.strip("\n").split("\n")})
def code(s): cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],
                           "source":s.strip("\n").split("\n")})
def fix(src):  # keep newlines on all but last line, like nbformat does
    return src
md(r"""
# T cell atlas TCRs scored against the SARS-CoV-2 epitopes - **res_af2_v4_allimmrep**

Takes the paired-chain TCRs out of `tcellatlas.h5ad` (3.69M cells), pairs them with the
SARS-CoV-2 epitopes from `table.tsv`, and prepares the TCRdock jobs needed to score them.
Model is the one trained in `2_0_RF_models_v3.ipynb`; the SARS-CoV-2 deployment on an
already-folded set is `2_3_sars_cov2_test_prediction.ipynb`.

Four things that decide what this notebook can and cannot report:

1. **No atlas TCR has a structure yet.** The model consumes only the 23 AF2 confidence
   features, so nothing can be scored until TCRdock has folded the complexes. Sections 1-5
   run today and end at a TCRdock input TSV; sections 6-7 are written to execute unchanged
   once the structures exist, and will raise until then.

2. **The atlas overlaps the functional screen by only 12 TCRs on the SARS-CoV-2 epitopes**
   (YLQ 7, TTD 5; 10 pos / 2 neg). That is a spot-check, not an AUC - one misranked TCR
   moves it a lot. The labelled validation set is the screen itself
   (`ttd_gil_ylq_nlv_glc_tcrdock_input.tsv`, 2,034 complexes, prepared by
   `../tcrdock/preprocess_ttd_validation.py`), which does not depend on the atlas.

3. **Read the h5ad with h5py, not anndata.** `anndata.read_h5ad(backed="r")` takes ~443 s
   to open this file; pulling the same `obs` columns straight out of the HDF5 categorical
   groups takes seconds. `X` is never needed here.

4. **This model cannot flag implausible pMHC** and **a single raw feature beats it on
   TCRvdb** (`-model_2_ptm_ft4_pae_0_2`: 0.818 vs 0.744). Both caveats carry over from
   `2_3`; gate on `model_2_ptm_ft4_plddt_1` and report the raw-feature baseline alongside
   any model number.
""")

code(r"""
from pathlib import Path
import json
import re

import h5py
import numpy as np
import pandas as pd

ATLAS = Path("/home/yzy21/rfs/rfs-teichlab-nfs-iCNyzSAaucw/lmd76/code_hpc/data/tcellatlas.h5ad")
TTD   = Path("ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv")
PANEL = Path("table.tsv")
OUT   = Path("dt_out/atlas_sarscov2")
OUT.mkdir(parents=True, exist_ok=True)
""")

md("## 1. The epitope panel")

code(r"""
panel = pd.read_csv(PANEL, sep="\t")
panel["mhc"] = panel["HLA"].str.replace(r"^HLA-", "", regex=True)
COVID_EPITOPES = panel.loc[panel["Organism"].str.contains("SARS", case=False), "Epitope"].tolist()
panel
""")

code(r"""
# the three non-SARS epitopes are the specificity control arm: an atlas TCR from a COVID
# donor should not score better against flu/CMV/EBV than against YLQ/TTD
CONTROL_EPITOPES = panel.loc[~panel["Epitope"].isin(COVID_EPITOPES), "Epitope"].tolist()
print("SARS-CoV-2 :", COVID_EPITOPES)
print("controls   :", CONTROL_EPITOPES)
""")

md("""
## 2. Atlas obs

Only the six TCR columns plus a little provenance. `vj_*` is the **alpha** chain
(CDR3a / TRAV / TRAJ), `vdj_*` is the **beta** chain (CDR3b / TRBV / TRBJ). Missing values
are stored as the literal string `"nan"`, not as HDF5 nulls, so they have to be replaced
explicitly or they survive every `dropna`.
""")

code(r"""
OBS_COLS = ["vj_aa", "vj_v", "vj_j", "vdj_aa", "vdj_v", "vdj_j",
            "pathogen", "pathogen_type", "disease", "donor_id", "severity", "tissue"]

def read_obs_categorical(path: Path, columns):
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        out = {}
        for name in columns:
            g = obs[name]
            cats = np.array([c.decode() if isinstance(c, bytes) else c
                             for c in g["categories"][:]], dtype=object)
            out[name] = pd.Categorical.from_codes(g["codes"][:], cats)
    df = pd.DataFrame(out)
    for c in df.columns:
        df[c] = df[c].astype(object)
    return df.replace("nan", np.nan)

obs = read_obs_categorical(ATLAS, OBS_COLS)
print(f"{len(obs):,} cells x {obs.shape[1]} columns")
obs.head(3)
""")

code(r"""
KEY6 = ["vj_aa", "vj_v", "vj_j", "vdj_aa", "vdj_v", "vdj_j"]
paired = obs.dropna(subset=KEY6)
print(f"cells with both chains and all four V/J genes: {len(paired):,} / {len(obs):,}")
""")

md("""
## 3. One row per TCR

Aggregate **before** filtering on pathogen, and take `in_covid` as "seen in at least one
SARS-CoV-2 sample". Deduplicating first and then filtering silently drops any TCR whose
first-seen cell happened to carry a different pathogen label - 6,824 TCRs here appear under
more than one pathogen, and that ordering alone moves the SARS-CoV-2 count by 1,140.
""")

code(r"""
grouped = paired.groupby(KEY6, observed=True)
tcr = grouped.agg(
    n_cells=("pathogen", "size"),
    n_donors=("donor_id", "nunique"),
    n_pathogens=("pathogen", "nunique"),
).reset_index()

covid_keys = set(map(tuple, paired.loc[paired["pathogen"] == "SARS-CoV-2", KEY6].values))
tcr["in_covid"] = [tuple(r) in covid_keys for r in tcr[KEY6].values]

print(f"distinct paired TCRs          : {len(tcr):,}")
print(f"  seen in a SARS-CoV-2 sample : {int(tcr.in_covid.sum()):,}")
print(f"  seen under >1 pathogen      : {int((tcr.n_pathogens > 1).sum()):,}")
tcr.head(3)
""")

code(r"""
# clonal expansion - the main non-label signal available for picking candidates
for k in (1, 2, 5, 10, 50):
    n = int((tcr.n_cells >= k).sum())
    print(f"  >={k:3d} cells : {n:>9,} TCRs   ({n / len(tcr):6.2%})")
""")

md("""
## 4. Overlap with the functional screen

`pos` / `neg` / `ambiguous` in the screen are strict one-hot - exactly one is set per row -
so `pos` is the validated-binder call directly. Collapse atlas TCRs onto the CDR3 pair
before merging, otherwise one screened TCR matching two atlas clonotypes that share a CDR3
pair but differ in V/J inflates the row count.
""")

code(r"""
ttd = pd.read_csv(TTD, low_memory=False)
assert (ttd[["pos", "neg", "ambiguous"]].sum(axis=1) == 1).all(), "labels are not one-hot"
print(f"{len(ttd)} screened TCRs | pos={ttd.pos.sum()} neg={ttd.neg.sum()} amb={ttd.ambiguous.sum()}")
ttd.groupby("epitope_aa")[["pos", "neg", "ambiguous"]].sum()
""")

code(r"""
atlas_pairs = (tcr.rename(columns={"vj_aa": "cdr3_alpha_aa", "vdj_aa": "cdr3_beta_aa"})
                  .groupby(["cdr3_alpha_aa", "cdr3_beta_aa"], as_index=False)
                  .agg(n_cells=("n_cells", "sum"),
                       in_covid=("in_covid", "max"),
                       n_atlas_clonotypes=("n_cells", "size")))

overlap = ttd.merge(atlas_pairs, on=["cdr3_alpha_aa", "cdr3_beta_aa"], how="inner")
print(f"screened rows matching the atlas : {len(overlap)} / {len(ttd)}")
print(f"distinct atlas CDR3 pairs        : {overlap.groupby(['cdr3_alpha_aa','cdr3_beta_aa']).ngroups}")
overlap.groupby("epitope_aa").agg(rows=("tcr_id", "size"), pos=("pos", "sum"),
                                  neg=("neg", "sum"), amb=("ambiguous", "sum"),
                                  atlas_cells=("n_cells", "sum"))
""")

code(r"""
# just the SARS-CoV-2 epitopes - this is the only labelled atlas subset there is
covid_overlap = overlap[overlap.epitope_aa.isin(COVID_EPITOPES)]
print(f"SARS-CoV-2 overlap: {len(covid_overlap)} TCRs "
      f"(pos={int(covid_overlap.pos.sum())}, neg={int(covid_overlap.neg.sum())}, "
      f"amb={int(covid_overlap.ambiguous.sum())})")
covid_overlap[["tcr_id", "epitope_aa", "hla_long", "cdr3_alpha_aa", "cdr3_beta_aa",
               "pos", "neg", "ambiguous", "n_cells", "n_donors" if "n_donors" in covid_overlap else "n_cells",
               "in_covid"]].sort_values("epitope_aa")
""")

code(r"""
# Why this overlap is small, and why CDR3b-only matching is not a way to make it bigger:
# matching on beta alone maps one atlas beta onto several screened TCRs with contradictory
# labels, so the "extra" matches it buys are not usable ground truth.
beta_only = ttd.merge(
    tcr[["vdj_aa", "n_cells"]].rename(columns={"vdj_aa": "cdr3_beta_aa"}).drop_duplicates(),
    on="cdr3_beta_aa", how="inner")
bo_covid = beta_only[beta_only.epitope_aa.isin(COVID_EPITOPES)]
print(f"CDR3b-only, SARS-CoV-2: {len(bo_covid)} matched rows from "
      f"{bo_covid.cdr3_beta_aa.nunique()} distinct betas")
print(f"  labels: pos={int(bo_covid.pos.sum())} neg={int(bo_covid.neg.sum())} "
      f"amb={int(bo_covid.ambiguous.sum())}")
conflict = (bo_covid.groupby("cdr3_beta_aa")[["pos", "neg"]].sum()
                    .query("pos > 0 and neg > 0"))
print(f"  betas carrying BOTH a pos and a neg label: {len(conflict)} <- not usable as truth")
""")

md("""
## 5. TCRdock input

Two things the germline database forces:

- the atlas writes the TRAV/DV genes **bare-concatenated** (`TRAV14DV4*01`), a third
  convention beyond the `/DV` and `_DV` forms seen elsewhere. The regex used by
  `../tcrdock/preprocess_ylq_glc_validation.py` (`_(DV\d+)`) matches nothing here and would
  silently drop 2,712 clonotypes, so use the lookbehind form below. It is idempotent on
  names that already carry the slash.
- a handful of genes have no structural alignment at all (`TRBV12-2`, `TRBV17`, `TRBV7-5`,
  and delta-chain `TRDV1` / `TRDJ1` miscalled into the beta columns). 13 TCRs in the whole
  atlas fail on these and simply get dropped.
""")

code(r"""
DV_RE = (r"(?<=[0-9])(DV[0-9]+)", r"/\1")

def normalise_v(s: pd.Series) -> pd.Series:
    return s.str.replace(DV_RE[0], DV_RE[1], regex=True)

tcr["va"] = normalise_v(tcr["vj_v"])
tcr["vb"] = normalise_v(tcr["vdj_v"])
print("bare-concat TRAV names repaired:",
      int((tcr["va"] != tcr["vj_v"]).sum()), "TCRs")
""")

code(r"""
import sys
sys.path.insert(0, "../tcrdock")
from combine_immrep_tcrvdb import load_valid_human_genes, resolve_gene_allele

valid = load_valid_human_genes()

def resolve_column(values, which):
    out, fallback = [], []
    for g in values:
        r, fb = resolve_gene_allele(g, valid[which])
        out.append(r)
        fallback.append(bool(fb))
    return out, fallback

cand = tcr.rename(columns={"vj_aa": "cdr3a", "vdj_aa": "cdr3b",
                           "vj_j": "ja", "vdj_j": "jb"}).copy()
for col, which in [("va", "va"), ("ja", "ja"), ("vb", "vb"), ("jb", "jb")]:
    cand[col], cand[f"{col}_allele_fallback"] = resolve_column(cand[col], which)

unresolved = cand[["va", "ja", "vb", "jb"]].isna().any(axis=1)
print(f"dropping {int(unresolved.sum())} TCRs with no modeled gene family")
cand = cand[~unresolved].copy()
print(f"{len(cand):,} TCRs are TCRdock-modellable ({len(cand)/len(tcr):.4%})")
""")

md(r"""
### Choosing which TCRs to fold

Folding is the binding constraint, not gene coverage: one complex takes ~187 s on an
A100-80GB at 4-way GPU sharing, so the 713,653 SARS-CoV-2 TCRs would be ~9,300 GPU-hours
against 2 epitopes. Pick a batch instead. `N_CANDIDATES` below is the only knob that
decides the bill.
""")

code(r"""
N_CANDIDATES = 500          # TCRs; the job is N_CANDIDATES x len(epitopes) complexes
SECONDS_PER_STRUCTURE = 187 # measured, A100-80GB at --parallel 4
MIN_CELLS = 2               # require some clonal expansion

pool = cand[cand.in_covid & (cand.n_cells >= MIN_CELLS)]
print(f"pool: {len(pool):,} expanded SARS-CoV-2 TCRs")

chosen = pool.sort_values(["n_cells", "n_donors"], ascending=False).head(N_CANDIDATES)
epitopes = COVID_EPITOPES + CONTROL_EPITOPES
n_struct = len(chosen) * len(epitopes)
print(f"chosen: {len(chosen)} TCRs x {len(epitopes)} epitopes = {n_struct:,} structures")
print(f"estimated {n_struct * SECONDS_PER_STRUCTURE / 3600 / 4:.1f} GPU-hours at --parallel 4")
""")

code(r"""
REQUIRED = ["organism", "mhc_class", "mhc", "peptide",
            "va", "ja", "cdr3a", "vb", "jb", "cdr3b"]

jobs = chosen.merge(panel.rename(columns={"Epitope": "peptide"})[["peptide", "mhc", "Abbreviation"]],
                    how="cross" if False else "cross")
jobs = (chosen.assign(_k=1)
              .merge(panel.rename(columns={"Epitope": "peptide", "Abbreviation": "epitope_abbrev"})
                          [["peptide", "mhc", "epitope_abbrev"]].assign(_k=1), on="_k")
              .drop(columns="_k"))
jobs["organism"] = "human"
jobs["mhc_class"] = 1
jobs["complex_name"] = (jobs["epitope_abbrev"] + "_atlas_"
                        + jobs.groupby("epitope_abbrev").cumcount().astype(str))
assert jobs["complex_name"].is_unique
assert jobs[REQUIRED].notna().all().all(), "TCRdock input has missing fields"

ordered = (["complex_name"] + REQUIRED
           + ["epitope_abbrev", "n_cells", "n_donors", "in_covid"]
           + [c for c in jobs.columns if c.endswith("_allele_fallback")])
jobs = jobs[ordered]
job_tsv = OUT / "atlas_sarscov2_tcrdock_input.tsv"
jobs.to_csv(job_tsv, sep="\t", index=False)
print(f"wrote {len(jobs):,} complexes -> {job_tsv}")
jobs.head(3)
""")

md(r"""
Submit with the batched generator - 200 complexes per GPU job, 4 sharing the card:

```bash
cd ../tcrdock
python create_tcrdock_batch_slurms.py \
  --input_tsv ../BEAM_comparison/dt_out/atlas_sarscov2/atlas_sarscov2_tcrdock_input.tsv \
  --out_root dt_out/atlas_sarscov2 --slurm_dir atlas_sarscov2_batched \
  --batch_size 200 --parallel 4 --time 06:00:00
for f in atlas_sarscov2_batched/batch_*.slurm; do sbatch $f; done
```

then collate the confidence metrics and add `pmhc_tcr_pae`:

```bash
python $TCRDOCK/add_pmhc_tcr_pae_to_tsvfile.py \
  --infile atlas_sarscov2_collated.tsv --outfile atlas_sarscov2_w_pae.tsv
```
""")

md("""
## 6. Scoring

Everything below needs the folded structures. `FOLDED` points at the collated results;
until that file exists the rest of the notebook will not run.
""")

code(r"""
FOLDED = OUT / "atlas_sarscov2_w_pae.tsv"
if not FOLDED.exists():
    raise FileNotFoundError(
        f"{FOLDED} does not exist yet - run the TCRdock jobs from section 5 first. "
        "Sections 1-5 above are complete and the input TSV is written.")
df = pd.read_csv(FOLDED, sep="\t")
print(f"{len(df):,} folded complexes")
""")

code(r"""
import joblib
from sklearn.ensemble import RandomForestClassifier

def load_rf_ensemble(prefix: str):
    prefix = Path(prefix)
    models = joblib.load(prefix.with_suffix(".joblib"))
    features = json.loads(prefix.with_suffix(".meta.json").read_text())["features"]
    return models, features

models, features = load_rf_ensemble("dt_out/res_af2_v4_allimmrep")
missing = [f for f in features if f not in df.columns]
assert not missing, f"folded table is missing model features: {missing}"

df["prediction"] = np.vstack([m.predict_proba(df[features])[:, 1] for m in models]).mean(axis=0)
df["plausible"] = df["model_2_ptm_ft4_plddt_1"]   # explicit pMHC plausibility gate, see caveat 4
df[["complex_name", "peptide", "prediction", "plausible"]].head()
""")

code(r"""
# SARS-CoV-2 vs the control epitopes, per TCR: does the model prefer the right epitope?
wide = df.pivot_table(index="cdr3b", columns="peptide", values="prediction")
have = [e for e in COVID_EPITOPES if e in wide.columns]
ctrl = [e for e in CONTROL_EPITOPES if e in wide.columns]
if have and ctrl:
    delta = wide[have].max(axis=1) - wide[ctrl].max(axis=1)
    print(f"TCRs scoring higher on a SARS-CoV-2 epitope than on any control: "
          f"{int((delta > 0).sum())} / {delta.notna().sum()}")
    print(delta.describe())
""")

md("""
## 7. Spot-check against the functional screen

Only the 12 overlapping SARS-CoV-2 TCRs have labels, so this is a sanity check on
direction, not a performance estimate. The AUC on 10 pos / 2 neg is reported for
completeness and should not be quoted on its own - the labelled validation set is the
screen itself (`4_validate_tcrvdb` equivalent for the 2,034-complex ttd job).
""")

code(r"""
from sklearn.metrics import roc_auc_score

labelled = df.merge(
    covid_overlap[["cdr3_alpha_aa", "cdr3_beta_aa", "epitope_aa", "pos", "neg", "ambiguous"]]
        .rename(columns={"cdr3_alpha_aa": "cdr3a", "cdr3_beta_aa": "cdr3b",
                         "epitope_aa": "peptide"}),
    on=["cdr3a", "cdr3b", "peptide"], how="inner")
labelled = labelled[labelled.ambiguous == 0]
print(f"{len(labelled)} scored complexes carry a screen label "
      f"(pos={int(labelled.pos.sum())}, neg={int(labelled.neg.sum())})")

if labelled.pos.nunique() == 2 and len(labelled) >= 5:
    auc = roc_auc_score(labelled.pos, labelled.prediction)
    base = roc_auc_score(labelled.pos, -labelled["model_2_ptm_ft4_pae_0_2"])
    print(f"  model AUC          : {auc:.3f}   (n={len(labelled)} - far too small to quote alone)")
    print(f"  -pae_0_2 baseline  : {base:.3f}")
else:
    print("  not enough labelled complexes on both sides for an AUC")
""")

md("""
## Summary

- `tcr` - one row per paired atlas TCR, with cell/donor counts and `in_covid`.
- `overlap` / `covid_overlap` - the screened TCRs the atlas actually contains.
- `jobs` - the TCRdock input written to `dt_out/atlas_sarscov2/`.
- `df` - folded complexes with `prediction`, once section 5's jobs have run.
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}
# nbformat wants trailing newlines on all but the last source line
for c in nb["cells"]:
    src = c["source"]
    c["source"] = [l + "\n" for l in src[:-1]] + [src[-1]]
json.dump(nb, open(NB, "w"), indent=1)
print(f"wrote {NB}: {len(cells)} cells")
