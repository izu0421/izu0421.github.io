import json
NB = "0_0_prepare_datasets.ipynb"
def C(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n")}
def M(s): return {"cell_type":"markdown","metadata":{},"source":s.strip("\n")}

cells = [
M("""
# 0_0 - Prepare datasets

Single place where every TCR-pMHC source is read, harmonised and combined. Downstream
notebooks (`2_6`, `4_7`, `6_0`) should read the files written here rather than re-deriving
the pool, so the training/test boundary is defined once.

### Sources

| source | file | role |
|---|---|---|
| `BEAM` | `dt/combined_BEAM_with_inSilicoNegatives_w_HIV_CMV_HPV.csv`, `type in (binder, negative_binder)` | train |
| `insilico` | same file, `type in (randomized, peptide, MHC)` | **excluded** |
| `HIV_CMV_HPV` | same file, `type` is NaN | **excluded** |
| `immrep25` | `../tcrdock/dt_out/tcrvdb_immrep/collated_results.tsv` | train |
| `immrep22_23` | `../tcrdock/dt_out/immrep22_immrep23/collated_results.tsv` | train |
| `tcrvdb` | `../tcrdock/dt_out/tcrvdb_immrep/collated_results.tsv` | **held-out test** |

### Why two sources are excluded

**`insilico`** - four fixed decoys built from the same 335 BEAM binder complexes (peptide
swap to `YLDAYNMMI`, MHC swap to C*06:01, random 9-mer `YNSHRACYS`, and both). They teach
peptide *plausibility*, not TCR binding. Removing them improves every binding metric
(TCRvdb pooled 0.700 -> 0.730). Keep them only if you need the model to flag implausible
pMHC - and even then `plddt_1` alone does that better (0.711 vs 0.669).

**`HIV_CMV_HPV`** - 4 real peptides labelled positive vs 646 randomised strings labelled
negative, so its only learnable contrast is plausibility. It reverses the meaning of
`plddt_1` (AUC 0.887 there vs 0.411 in real BEAM) and collapses the unseen test peptide
YLQPRTFLL from 0.665 to 0.337.

### Leakage policy

TCRvdb is the external test set. Two things are stripped from training:

1. exact `(cdr3a, cdr3b, peptide)` rows that also appear in TCRvdb;
2. **all rows of the TCRvdb peptides** (`YLQPRTFLL`, `GLCTLVAML`) from every source,
   including GLCTLVAML's 877 BEAM rows. Without (2), TCRvdb's GLCTLVAML result is a
   seen-epitope number (0.68 with them in, ~0.50 with them out).

### Outputs

| file | contents |
|---|---|
| `dt/combined_all_sources.tsv` | every row from every source, harmonised, with `source` / `role` / leakage flags. Nothing dropped - filter it yourself to change policy. |
| `dt/training_pool.tsv` | the leak-free training pool |
| `dt/test_tcrvdb.tsv` | the held-out test set |
"""),
C('''
import numpy as np
import pandas as pd
from pathlib import Path

pd.set_option("display.width", 160)

BEAM_FILE   = "dt/combined_BEAM_with_inSilicoNegatives_w_HIV_CMV_HPV.csv"
TCRVDB_IMM  = "../tcrdock/dt_out/tcrvdb_immrep/collated_results.tsv"
IMMREP2223  = "../tcrdock/dt_out/immrep22_immrep23/collated_results.tsv"

# sources used for training; everything else is kept in the combined file but flagged out
TRAIN_SOURCES = ["BEAM", "immrep25", "immrep22_23"]
TEST_SOURCE   = "tcrvdb"
LEAKY_PEPTIDES = ["YLQPRTFLL", "GLCTLVAML"]        # the TCRvdb peptides
TCR_KEY = ["cdr3a", "cdr3b", "peptide"]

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
META = ["peptide", "mhc", "cdr3a", "cdr3b", "va", "ja", "vb", "jb"]


def add_pmhc_tcr_pae(df, model_name="model_2_ptm_ft4"):
    """Mean PAE over all pMHC-TCR residue pairs. Same as TCRdock's
    add_pmhc_tcr_pae_to_tsvfile.py. Collated files do not always carry it."""
    out = []
    for _, l in df.iterrows():
        cs = l.target_chainseq.split("/")
        n = len(cs)
        assert n in (4, 5)                       # MHC class I or II
        pmhc, tcr = range(n - 2), range(n - 2, n)
        tot = 0.0
        for i in pmhc:
            for j in tcr:
                tot += len(cs[i]) * len(cs[j]) * (
                    l[f"{model_name}_pae_{i}_{j}"] + l[f"{model_name}_pae_{j}_{i}"])
        out.append(tot / (2 * sum(len(cs[x]) for x in pmhc)
                            * sum(len(cs[x]) for x in tcr)))
    df = df.copy()
    df["pmhc_tcr_pae"] = out
    return df


def ensure_pae(df, name):
    if "pmhc_tcr_pae" not in df.columns or df["pmhc_tcr_pae"].isna().all():
        print(f"   {name}: computing pmhc_tcr_pae ({len(df)} rows) ...")
        df = add_pmhc_tcr_pae(df)
    return df
'''),
M("## 1. Read every source and harmonise"),
C('''
frames = []

# --- BEAM file: three distinct sub-populations, split by `type` -----------------
beam_all = pd.read_csv(BEAM_FILE, low_memory=False)
beam_all["positive"] = beam_all["positive"].astype(int)
beam_all["peptide"]  = beam_all["peptide"].astype(str)
print("BEAM file:", len(beam_all), "rows |", beam_all["type"].value_counts(dropna=False).to_dict())

for src, mask in [
    ("BEAM",        beam_all["type"].isin(["binder", "negative_binder"])),
    ("insilico",    beam_all["type"].isin(["randomized", "peptide", "MHC"])),
    ("HIV_CMV_HPV", beam_all["type"].isna()),
]:
    frames.append(beam_all[mask].assign(source=src))

# --- IMMREP25 and TCRvdb share one collated file --------------------------------
tv_imm = ensure_pae(pd.read_csv(TCRVDB_IMM, sep="\\t"), "tcrvdb_immrep")
tv_imm["positive"] = tv_imm["label"].astype(int)
tv_imm["peptide"]  = tv_imm["peptide"].astype(str)
frames.append(tv_imm[tv_imm["sources"] == "immrep25"].assign(source="immrep25"))
frames.append(tv_imm[tv_imm["sources"] == "tcrvdb"].assign(source="tcrvdb"))

# --- IMMREP22 + IMMREP23 --------------------------------------------------------
i2223 = ensure_pae(pd.read_csv(IMMREP2223, sep="\\t"), "immrep22_23")
i2223["positive"] = i2223["label"].astype(int)
i2223["peptide"]  = i2223["peptide"].astype(str)
frames.append(i2223.assign(source="immrep22_23"))

keep_cols = FEATURES + META + ["positive", "source"]
combined = pd.concat([f.reindex(columns=keep_cols) for f in frames], ignore_index=True)
combined["role"] = np.where(combined.source == TEST_SOURCE, "test",
                     np.where(combined.source.isin(TRAIN_SOURCES), "train", "excluded"))
print(f"\\ncombined: {len(combined)} rows, {combined.peptide.nunique()} peptides")
combined.groupby(["role", "source"]).agg(
    rows=("positive", "size"), peptides=("peptide", "nunique"),
    binder_rate=("positive", "mean")).round(3)
'''),
M("## 2. Flag leakage against the TCRvdb test set"),
C('''
test = combined[combined.role == "test"]
test_keys = set(map(tuple, test[TCR_KEY].astype(str).values))

combined["dup_with_test"] = [tuple(r) in test_keys
                             for r in combined[TCR_KEY].astype(str).values]
combined["leaky_peptide"] = combined.peptide.isin(LEAKY_PEPTIDES)
# a training row is usable only if it is neither
combined["use_for_training"] = (
    (combined.role == "train") & ~combined.dup_with_test & ~combined.leaky_peptide
)

audit = (combined[combined.role == "train"]
         .groupby("source")
         .agg(rows=("positive", "size"),
              dup_rows=("dup_with_test", "sum"),
              leaky_rows=("leaky_peptide", "sum"),
              kept=("use_for_training", "sum")))
print("leakage audit (training sources only):")
display(audit)
print(f"\\nTCRvdb peptides held out of training: {LEAKY_PEPTIDES}")
for p in LEAKY_PEPTIDES:
    n = int((combined[combined.role == "train"].peptide == p).sum())
    print(f"   {p}: {n} training rows removed")
'''),
M("## 3. Checks"),
C('''
train = combined[combined.use_for_training]
checks = []
checks.append(("no leaky peptide in training",
               not set(train.peptide) & set(LEAKY_PEPTIDES)))
checks.append(("no test row duplicated in training",
               not set(map(tuple, train[TCR_KEY].astype(str).values)) & test_keys))
checks.append(("no NaN in features (training)", int(train[FEATURES].isna().sum().sum()) == 0))
checks.append(("no NaN in features (test)", int(test[FEATURES].isna().sum().sum()) == 0))
checks.append(("both classes present in training", train.positive.nunique() == 2))
checks.append(("excluded sources really excluded",
               not set(combined[combined.role == "excluded"].index) & set(train.index)))
for name, passed in checks:
    print(f"   {'PASS' if passed else 'FAIL'}  {name}")
assert all(p for _, p in checks), "a dataset check failed"
print(f"\\nTRAIN {len(train)} rows / {train.peptide.nunique()} peptides "
      f"(binder rate {train.positive.mean():.3f})")
print(f"TEST  {len(test)} rows / {test.peptide.nunique()} peptides "
      f"(binder rate {test.positive.mean():.3f})")
'''),
M("## 4. Write"),
C('''
Path("dt").mkdir(exist_ok=True)
combined.to_csv("dt/combined_all_sources.tsv", sep="\\t", index=False)
train.to_csv("dt/training_pool.tsv", sep="\\t", index=False)
test.to_csv("dt/test_tcrvdb.tsv", sep="\\t", index=False)
for f in ["dt/combined_all_sources.tsv", "dt/training_pool.tsv", "dt/test_tcrvdb.tsv"]:
    print(f"wrote {f}  ({len(pd.read_csv(f, sep=chr(9)))} rows)")
print("\\nTo change what is in the pool, edit TRAIN_SOURCES / LEAKY_PEPTIDES above and"
      "\\nre-run - dt/combined_all_sources.tsv keeps every row either way.")
'''),
M("""
## Per-peptide summary

Binder rate varies enormously between peptides (0.00 to 1.00). That is what lets a model
score well by recognising *which peptide* a row is rather than whether the TCR binds, so
any AUC pooled across peptides is inflated. Report within-peptide AUC.
"""),
C('''
per_pep = (combined[combined.role != "excluded"]
           .groupby(["role", "source", "peptide"])
           .agg(n=("positive", "size"), binder_rate=("positive", "mean"))
           .round(3).sort_values(["role", "n"], ascending=[True, False]))
print(f"{len(per_pep)} (role, source, peptide) groups; "
      f"binder rate range {per_pep.binder_rate.min():.3f} - {per_pep.binder_rate.max():.3f}")
per_pep.head(30)
'''),
]
json.dump({"cells": cells,
           "metadata": {"kernelspec": {"display_name": "cell2tcr", "language": "python",
                                        "name": "cell2tcr"},
                        "language_info": {"name": "python"}},
           "nbformat": 4, "nbformat_minor": 5},
          open(NB, "w"), indent=1)
print(f"wrote {NB}: {len(cells)} cells")
