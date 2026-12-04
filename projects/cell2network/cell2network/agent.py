"""
agent.py — LLM-navigated cascade reconstruction (the centerpiece).

Given a seeded signed network (graph.seed_network) and the observed KD DEGs,
the agent proposes candidate paths target -> ... -> TF and, at each step,
reasons about (a) sign consistency vs observed DEG direction, (b) context
plausibility in a stimulated CD4 cell, (c) evidence strength. It prunes
implausible paths, ranks intermediate nodes by centrality x druggability, and
emits a mechanism narrative + confidence + citations.

Public API (Stage 3):
    run(target_gene, degs, context) -> dict  # matches c2n_<disease>_<target>.json
"""
from __future__ import annotations

# TODO(Track Tool): implement the agent loop (spec §5, steps 1-5).
#   1. anchor the effect: TF activity on DEGs (decoupler + DoRothEA)
#   2. seed the graph (graph.seed_network)
#   3. agent navigation: propose/prune paths with sign+context+evidence reasoning
#   4. expose intervention points: centrality x druggability (druggability.py)
#   5. explain: narrative + confidence + citations


def run(target_gene, degs, context):
    raise NotImplementedError("agent.run — Stage 3 scaffold")
