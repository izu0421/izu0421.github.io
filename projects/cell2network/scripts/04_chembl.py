#!/usr/bin/env python
"""
04_chembl.py — Stage 4 (Track Tool).

Goal: for the target + each druggable intermediate node from cell2network,
find compounds — prioritising approved / clinical-phase drugs, DIRECTION-AWARE
(need an inhibitor if the node is pro-inflammatory).

Method (see spec §4 Stage 4):
  gene -> UniProt (id_map.tsv) -> ChEMBL target -> activities (pChEMBL >= 6)
  -> filter by max_phase (4 = approved) and MoA (ANTAGONIST/INHIBITOR vs agonist)
  to match desired direction.

Inputs:  cell2network c2n_*.json (Stage 3) + id_map.tsv
Output:  results/drug_candidates.parquet (schema: results/README_contracts.md)

STATUS: scaffold. Uses the ChEMBL REST API (or bulk SQLite) on demand.
"""
from __future__ import annotations

# TODO(Track Tool): implement. Can be developed against the mock c2n_*.json
# produced by running cell2network on results/mock_reversal_ranking.parquet.

if __name__ == "__main__":
    raise SystemExit(
        "04_chembl.py is a scaffold — implement Stage 4 (Track Tool)."
    )
