import json, shutil, re
SP = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
NB = "2_0_RF_models_v3.ipynb"
shutil.copy(NB, f"{SP}/2_0_prestrip_backup.ipynb")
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
# v4 RF training — BEAM + IMMREP22/23/25, AF2 features only

Saved as **`dt_out/res_af2_v4_allimmrep`**.

### Training pool

| source | in? | note |
|---|---|---|
| real BEAM (`binder` / `negative_binder`) | yes | |
| **in-silico decoys** (`randomized` / `peptide` / `MHC`) | **NO** | removing them improves every binding metric (TCRvdb pooled AUC 0.700 → 0.730). They teach peptide *plausibility*, not TCR binding. |
| **HIV/CMV/HPV block** (`type` is NaN) | **NO** | 4 real peptides labelled positive against 646 randomised strings labelled negative, so its only learnable contrast is plausibility. It reverses the meaning of `plddt_1` (AUC 0.887 within that block vs 0.411 in real BEAM). |
| IMMREP25 | yes | 2,000 rows, 20 peptides |
| IMMREP22 + IMMREP23 | yes | `../tcrdock/dt_out/immrep22_immrep23/` |

### Leakage removal

TCRvdb is the test set, so every exact `(cdr3a, cdr3b, peptide)` row it shares with any
training source is stripped. `YLQPRTFLL` is additionally removed from training in full;
`GLCTLVAML` is kept.

### Measured performance

| | AUC |
|---|---|
| mean per-run AUC (single forest, own fold) | **0.814 ± 0.007** |
| ensemble on the internal holdout | **0.848** |
| ensemble on TCRvdb (`2_1`) | **0.744** |

Two things to keep attached to these numbers:

- **The ensemble is not what `metrics.csv` reports.** That file holds per-run AUCs, each
  from one forest on its own fold. The ensemble averages all of them and scores higher.
- **A single raw feature is competitive.** `-model_2_ptm_ft4_pae_0_2` reaches 0.818 on
  TCRvdb against the model's 0.744 (`2_1`). Worth reporting alongside any model-based claim.
""")

# --- LEAKY_PEPTIDES comment -------------------------------------------------
i = idx("LEAKY_PEPTIDES = ")
put(i, "".join(C[i]["source"]).replace(
    'LEAKY_PEPTIDES = ["YLQPRTFLL"]   # only the SARS-CoV-2 epitope is held out;\n'
    '                                 # GLCTLVAML (EBV) stays in - see header',
    'LEAKY_PEPTIDES = ["YLQPRTFLL"]   # removed from training in full; GLCTLVAML is kept'))

# --- holdout construction ---------------------------------------------------
i = idx("df_pool, df_hold = _tts0")
s = "".join(C[i]["source"])
s = s.replace("""# --- a genuine internal holdout ------------------------------------------------
# Each forest in the ensemble is fitted on its OWN random split of whatever it is
# given, so rows held out from forest i are still seen by forests j != i. Scoring the
# ensemble on any such split therefore measures memorisation, not generalisation -
# with max_depth=None it returns AUC 1.000. So carve a holdout ONCE, up front, keep it
# out of every forest, and use it for the ensemble-level numbers.""",
"""# --- a genuine internal holdout ------------------------------------------------
# Each forest is fitted on its OWN random split of whatever it is given, so rows held
# back from forest i are still trained on by forests j != i. Scoring the ensemble on any
# such split therefore measures memorisation - with max_depth=None it returns AUC 1.000.
# So carve a holdout ONCE, up front, keep it out of every forest, and use it for the
# ensemble-level numbers.""")
s = re.sub(r'print\(f"\\nensemble will train on .*?\n.*?\n.*?\)\n',
           'print(f"\\\\nensemble trains on {len(df_pool)} rows; {len(df_hold)} rows held out "\n'
           '      f"from every forest ({df_hold.positive.mean():.3f} positive)")\n', s, flags=re.S)
put(i, s)

# --- ensemble scored on the holdout ----------------------------------------
put(idx("within_peptide_auc"), '''# Ensemble scored on the holdout that no forest ever saw.
p = np.vstack([m.predict_proba(df_hold[FEATURES])[:, 1]
               for m in res_af2_v4.models]).mean(axis=0)
d = df_hold.assign(p=p)

print(f"internal holdout ({len(d)} rows, unseen by every forest)")
print(f"   pooled AUC {roc_auc_score(d.positive, d.p):.3f}")
for s_ in sorted(df_full.source.unique()):
    g = d[d.source == s_]
    if len(g) >= 20 and g.positive.nunique() == 2:
        print(f"      {s_:12s} {roc_auc_score(g.positive, g.p):.3f}  (n={len(g)})")
''')

# --- external test ----------------------------------------------------------
put(idx("TCRvdb pooled AUC"), '''pt = np.vstack([m.predict_proba(tcrvdb[FEATURES])[:, 1]
                for m in res_af2_v4.models]).mean(axis=0)
t = tcrvdb.assign(p=pt)
print(f"TCRvdb pooled AUC {roc_auc_score(t.positive, t.p):.3f}   (n={len(t)})")

print("\\nsingle-feature baselines on the same rows (the bar to beat):")
for nm, sc in [("-pae_0_2", -t.model_2_ptm_ft4_pae_0_2),
               ("-pmhc_tcr_pae", -t.pmhc_tcr_pae),
               ("plddt_1", t.model_2_ptm_ft4_plddt_1)]:
    print(f"   {nm:16s} {roc_auc_score(t.positive, sc):.3f}")
''')

# --- any remaining prose mentions -------------------------------------------
for c in C:
    s = "".join(c["source"])
    o = s
    s = s.replace("<- the honest internal number", "")
    s = s.replace("   <- inflated by peptide identity", "")
    s = s.replace("<- per held-out peptide (honest)", "")
    s = s.replace("   <- mixes a seen and an unseen epitope; do not quote alone", "")
    s = s.replace("   <- pooled", "")
    if s != o:
        c["source"] = s
        if c["cell_type"] == "code": c["outputs"] = []; c["execution_count"] = None

json.dump(nb, open(NB, "w"), indent=1)
txt = "\n".join("".join(c["source"]) for c in C)
print(f"2_0 stripped | within-pep {len(re.findall(r'within[_ -]pep', txt, re.I))} | "
      f"unseen/generalis/LOPO {len(re.findall(r'unseen|generalis|LOPO|seen-epitope|new epitope', txt, re.I))}")
