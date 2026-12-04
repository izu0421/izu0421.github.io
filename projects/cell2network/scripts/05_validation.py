#!/usr/bin/env python
"""
05_validation.py — Stage 5 (either track).

Goal: independent evidence that a nominated drug reverses the disease signature.

Readout (see spec §4 Stage 5):
  Self-consistency (strong, internal): an inhibitor should phenocopy the KD
  of its target -> that KD signature should reverse the disease signature.
  Needs no new data — the perturb atlas already has it.

Tahoe (orthogonal, external) is DISABLED for now per team decision. The
`tahoe_reversal_score` column in the contract is left null. Do NOT drop the
column — keeping it preserves the frozen schema if Tahoe is re-enabled.

Inputs:  results/disease_signatures.parquet, results/drug_candidates.parquet,
         perturb-seq DE tables
Output:  results/validation_report.parquet (schema: results/README_contracts.md)

STATUS: scaffold.
"""
from __future__ import annotations

# TODO: implement self-consistency (internal, no downloads).
#       Leave tahoe_reversal_score = null (Tahoe disabled).

if __name__ == "__main__":
    raise SystemExit(
        "05_validation.py is a scaffold — implement Stage 5."
    )
