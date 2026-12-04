"""
cell2network — given a target gene and its KD DEG signature, reconstruct the
signed signalling cascade connecting target to effect and expose druggable
intermediate nodes.

Modules (Stage 3, Track Tool):
  graph        seed the signed directed neighborhood from OmniPath/SIGNOR/Reactome
  agent        LLM-navigated path search with sign/context/evidence reasoning
  baseline     deterministic baseline (signed shortest paths / PCSF) for rigor
  druggability ChEMBL-backed druggability annotation of nodes

The agent-vs-baseline comparison is itself a result (spec §5).
"""
__version__ = "0.0.1"
