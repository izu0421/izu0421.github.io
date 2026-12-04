"""
baseline.py — deterministic baseline for the agent-vs-baseline comparison.

Implements a non-agentic path finder so we can show, side by side, where the
agent recovers biology (correct sign/mechanism) that the baseline misses or
mis-signs. Options: signed shortest paths, or Prize-Collecting Steiner Forest
(PCSF via pcst_fast), or CARNIVAL-style ILP.

Public API (Stage 3):
    signed_shortest_paths(graph, target, tfs) -> subnetwork dict
    pcsf(graph, terminals, prizes) -> subnetwork dict
"""
from __future__ import annotations

# TODO(Track Tool): implement. This comparison IS a result (spec §5).


def signed_shortest_paths(graph, target, tfs):
    raise NotImplementedError("baseline.signed_shortest_paths — Stage 3 scaffold")


def pcsf(graph, terminals, prizes):
    raise NotImplementedError("baseline.pcsf — Stage 3 scaffold")
