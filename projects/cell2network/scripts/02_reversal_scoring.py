#!/usr/bin/env python
"""
02_reversal_scoring.py — Stage 2 (Track Data). THE SPINE.

Goal: rank the ~18k CRISPRi knockdowns by how well each KD signature
ANTI-CORRELATES with the disease direction, per activation context.

Method (see spec §4 Stage 2):
  - connectivity-map style: score(d, p) = signed cosine / weighted connectivity
    of disease vector d against perturbation vector p (or GSEA-style enrichment
    of disease-up genes in KD-down set and vice versa)
  - compute separately for rest / stim8 / stim48; report best context per gene
  - empirical p via label-shuffled perturbations
  - positive-control check: silencing a known pro-inflammatory driver should
    reverse; silencing FOXP3 (Treg) should worsen
  - donor-holdout reproducibility of top hits

Inputs:  results/disease_signatures.parquet (Stage 1) + perturb-seq DE tables (data/)
Output:  results/reversal_ranking.parquet (schema: results/README_contracts.md)

STATUS: scaffold. Requires Stage 1 output + perturb-seq DE tables in data/.
"""
from __future__ import annotations

# TODO(Track Data): implement. Until then, Track Tool uses
# results/mock_reversal_ranking.parquet (written by 00_setup.py).

if __name__ == "__main__":
    raise SystemExit(
        "02_reversal_scoring.py is a scaffold — implement Stage 2 (Track Data). "
        "Needs Stage 1 signatures + perturb-seq DE tables in data/."
    )
