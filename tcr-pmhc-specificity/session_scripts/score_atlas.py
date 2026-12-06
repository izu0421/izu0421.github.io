#!/usr/bin/env python3
import json, joblib
import numpy as np, pandas as pd
from pathlib import Path

PREFIX = Path("dt_out/res_af2_v4_allimmrep")
models = joblib.load(PREFIX.with_suffix(".joblib"))
FEATURES = json.loads(PREFIX.with_suffix(".meta.json").read_text())["features"]
print(f"{len(models)} forests, {len(FEATURES)} features")

FOLD = "../tcrdock/dt_out/atlas_tcrdist_matches/collated_results_w_pae.tsv"
d = pd.read_csv(FOLD, sep="\t")
missing = [f for f in FEATURES if f not in d.columns]
assert not missing, missing
print(f"{len(d)} folded atlas complexes")

P = np.vstack([m.predict_proba(d[FEATURES])[:, 1] for m in models])
d["prediction"] = P.mean(axis=0)
d["prediction_sd"] = P.std(axis=0)

# join the TCRdist match metadata back on
m = pd.read_csv("dt_out/atlas_sarscov2/atlas_tcrdist_matches_lt35.tsv", sep="\t")
print("match-table cols:", list(m.columns))
print(f"match table: {len(m)} rows")
d.to_csv("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/atlas_scored_raw.tsv", sep="\t", index=False)

for thr in (0.3, 0.4, 0.5):
    print(f"  prediction >= {thr}: {(d.prediction>=thr).sum():3d} / {len(d)}")
print()
print(d.groupby("peptide")[["prediction","pmhc_tcr_pae"]].describe().round(3).to_string())
