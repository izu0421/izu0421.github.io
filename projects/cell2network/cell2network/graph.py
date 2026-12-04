"""
graph.py — seed a signed, directed signalling neighborhood.

Pulls the signed directed edges around a target gene and a set of anchor TFs
from OmniPath (which aggregates SIGNOR, Reactome, etc.), builds a networkx
DiGraph with a `sign` in {+1, -1} and an `evidence` payload per edge.

Public API (Stage 3):
    seed_network(target, tfs, resources=("SIGNOR","Reactome"), max_hops=3) -> nx.DiGraph
"""
from __future__ import annotations

# TODO(Track Tool): implement with the `omnipath` package.


def seed_network(target, tfs, resources=("SIGNOR", "Reactome"), max_hops=3):
    raise NotImplementedError("graph.seed_network — Stage 3 scaffold")
