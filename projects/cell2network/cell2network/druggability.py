"""
druggability.py — annotate nodes with whether ChEMBL has a ligand.

Used by agent.run to rank intermediate nodes (centrality x druggability) and
shared with scripts/04_chembl.py so the "is this druggable" logic lives in one
place.

Public API (Stage 3):
    is_druggable(gene, id_map) -> bool
    druggability_score(gene, id_map) -> float   # 0..1
"""
from __future__ import annotations

# TODO(Track Tool): implement against ChEMBL (REST or bulk SQLite).


def is_druggable(gene, id_map):
    raise NotImplementedError("druggability.is_druggable — Stage 3 scaffold")


def druggability_score(gene, id_map):
    raise NotImplementedError("druggability.druggability_score — Stage 3 scaffold")
