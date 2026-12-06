import json, shutil, re
SP="/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
NB="6_0_sars_cov2_test_prediction.ipynb"
shutil.copy(NB, f"{SP}/6_0_prerecal_backup.ipynb")
nb=json.load(open(NB)); cells=nb["cells"]

THRESH_CELL = '''
# --- Decision thresholds, recalibrated for res_af2_v3_beam_immrep -------------
# The old 0.218 / 0.436 / 0.654 were tuned on res_af2_v2_lowFNR and do NOT transfer:
# this model's scores sit higher (held-out mean ~0.43), so 0.218 now passes ~90% of rows.
# Derive them instead from a held-out 20% of the SAME pool the model was trained on,
# so they stay correct if the model is retrained.
from sklearn.model_selection import train_test_split as _tts
from sklearn.metrics import precision_recall_curve as _prc, roc_curve as _roc

_beam = pd.read_csv("dt/combined_BEAM_with_inSilicoNegatives_w_HIV_CMV_HPV.csv", low_memory=False)
_beam = _beam[_beam["type"].isin(["binder", "negative_binder"])].copy()
_beam["positive"] = _beam["positive"].astype(int)
_imm = pd.read_csv("dt_out/tcrvdb_immrep_w_pae_w_prediction_v3.tsv", sep="\\t")
_imm = _imm[_imm["sources"] == "immrep25"].copy()
_imm["positive"] = _imm["label"].astype(int)
_pool = pd.concat([_beam[features + ["positive"]], _imm[features + ["positive"]]],
                  ignore_index=True)
_, _te = _tts(_pool, test_size=0.2, random_state=0, stratify=_pool["positive"])
_p = np.vstack([m.predict_proba(_te[features])[:, 1] for m in model[0]]).mean(axis=0)

_prec, _rec, _thr = _prc(_te["positive"], _p); _thr = np.append(_thr, 1.0)
_fpr, _tpr, _rthr = _roc(_te["positive"], _p)

def _thr_at_recall(target):
    i = np.where(_rec >= target)[0]
    return float(_thr[i[-1]]) if len(i) else 0.0

THR_R90 = _thr_at_recall(0.90)   # lenient  - replaces old 0.218
THR_R80 = _thr_at_recall(0.80)   # moderate - replaces old 0.436
THR_R50 = _thr_at_recall(0.50)   # strict   - replaces old 0.654

_rows = []
for _name, _t in [("R90 (lenient)", THR_R90), ("R80 (moderate)", THR_R80),
                  ("R50 (strict)", THR_R50)]:
    _yh = (_p >= _t).astype(int)
    _tp = int(((_yh == 1) & (_te.positive == 1)).sum()); _fn = int(((_yh == 0) & (_te.positive == 1)).sum())
    _fp = int(((_yh == 1) & (_te.positive == 0)).sum()); _tn = int(((_yh == 0) & (_te.positive == 0)).sum())
    _rows.append({"level": _name, "threshold": round(_t, 3),
                  "recall": round(_tp / (_tp + _fn), 3), "FPR": round(_fp / (_fp + _tn), 3),
                  "precision": round(_tp / (_tp + _fp), 3) if (_tp + _fp) else np.nan})
print(f"held-out calibration set: {len(_te)} rows, {_te.positive.mean():.3f} positive")
pd.DataFrame(_rows)
'''.strip()

# insert the calibration cell straight after the model-load cell (11)
ins = None
for i, c in enumerate(cells):
    for _line in "".join(c["source"]).split("\n"):
        if "load_rf_ensemble(prefix" in _line and not _line.strip().startswith("#"):
            ins = i + 1
assert ins is not None, "model-load cell not found"
cells.insert(ins, {"cell_type": "code", "metadata": {}, "execution_count": None,
                   "outputs": [], "source": THRESH_CELL})
print(f"inserted calibration cell at {ins}")

# rewrite every use of the stale constants
n = 0
for c in cells:
    if c["cell_type"] != "code":
        continue
    s = o = "".join(c["source"])
    s = s.replace('plt.axhline(0.218, color="black", linestyle="--", linewidth=1) #FNR = 0.027',
                  'plt.axhline(THR_R90, color="black", linestyle="--", linewidth=1)   # recall 0.90')
    s = s.replace('plt.axhline(0.218*2, color="black", linestyle="--", linewidth=1) #FNR = 0.0028',
                  'plt.axhline(THR_R50, color="black", linestyle="--", linewidth=1)   # recall 0.50')
    s = s.replace('plt.axhline(0.218, color="black", linestyle="--", linewidth=1, label="FNR 0.027")',
                  'plt.axhline(THR_R90, color="black", linestyle="--", linewidth=1, label="recall 0.90")')
    s = s.replace('plt.axhline(0.218*2, color="black", linestyle="--", linewidth=1, label="FNR 0.0028")',
                  'plt.axhline(THR_R50, color="black", linestyle="--", linewidth=1, label="recall 0.50")')
    s = s.replace("df_query_0218 = df[df['prediction'] > 0.218]",
                  "df_query_r90 = df[df['prediction'] > THR_R90]   # lenient")
    s = s.replace("df_query_0436 = df[df['prediction'] > 0.436]",
                  "df_query_r80 = df[df['prediction'] > THR_R80]   # moderate")
    s = s.replace("df_query_0654 = df[df['prediction'] > 0.654]",
                  "df_query_r50 = df[df['prediction'] > THR_R50]   # strict")
    s = re.sub(r"\bdf_query_0218\b", "df_query_r90", s)
    s = re.sub(r"\bdf_query_0436\b", "df_query_r80", s)
    s = re.sub(r"\bdf_query_0654\b", "df_query_r50", s)
    if s != o:
        c["source"] = s; c["outputs"] = []; c["execution_count"] = None; n += 1
print(f"rewrote {n} cells")

# note in the intro
cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "# SARS-CoV-2 enriched set - scored with **res_af2_v3_beam_immrep**\n\n"
    "Reweighted from `res_af2_v2_lowFNR`. Two things changed that affect every number below:\n\n"
    "1. **New model** - trained on real BEAM + IMMREP25, AF2 features only, no in-silico\n"
    "   negatives (`2_6_RF_models_v3.ipynb`). External TCRvdb AUC 0.717.\n"
    "2. **New thresholds** - `THR_R90` / `THR_R80` / `THR_R50`, derived in-notebook from a\n"
    "   held-out 20% of the training pool at target recall 0.90 / 0.80 / 0.50. The old\n"
    "   0.218 / 0.436 / 0.654 were tuned on the previous model and are not comparable:\n"
    "   this model scores higher, so 0.218 would now pass ~90% of rows.\n\n"
    "Hit counts here are therefore **not** directly comparable to the previous version of\n"
    "this notebook."})

json.dump(nb, open(NB, "w"), indent=1)
print(f"wrote {NB}: {len(cells)} cells")
