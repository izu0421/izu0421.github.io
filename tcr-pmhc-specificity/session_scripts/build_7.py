import json, re
from pathlib import Path

src = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/make_overview_figures.py").read_text()

def grab(start, end=None):
    i = src.index(start)
    j = src.index(end) if end else len(src)
    return src[i:j].rstrip()

def C(s): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":s.strip("\n")}
def M(s): return {"cell_type":"markdown","metadata":{},"source":s.strip("\n")}

imports = grab("import json", "# ------------------------------------------------")
# notebook should show figures inline, not use the Agg backend
imports = imports.replace('matplotlib.use("Agg")\n', "")

overview_fn = grab("def dataset_overview():", "# Figure 2 - chord diagram")
chain_const = grab("# TCRdock chain order", "def _chord(")
chord_helpers = grab("def _chord(", "def chord_importance(")
gini_fn = grab("def chord_importance(", "def chord_permutation(")
perm_fn = grab("def chord_permutation(", 'if __name__ ==')

cells = [
M("""
# 7 — Summary figures

Two figures for the paper, plus a diagnostic variant:

| output | what it shows |
|---|---|
| `figures/dataset_overview.pdf` | which dataset feeds which pipeline stage, with cohort sizes and TCR–pHLA binding status |
| `figures/chord_feature_importance.pdf` | chain-pair PAE importance (Gini) as a chord diagram over HLA / peptide / TCRα / TCRβ |
| `figures/chord_feature_importance_permutation.pdf` | the same diagram built from **permutation** importance on held-out peptides |

All output is Illustrator-friendly: `pdf.fonttype = 42` embeds TrueType, so text stays
selectable and editable rather than being converted to outlines.

**Kernel:** this notebook needs `pycirclize`, which is in the `stcrpy` environment.
"""),
C(imports),
M("""
## 1. Dataset overview

Rows are pipeline stages, columns are datasets, a dot means that stage consumes that
dataset. Dot colour is how the TCR–pHLA binding label was obtained.

The three status colours were checked computationally rather than by eye — worst
normal-vision ΔE **27.1** (floor 15) and worst CVD ΔE **17.5** across deuteranopia,
protanopia and tritanopia (target 8), so the categories stay distinguishable.
"""),
C(overview_fn + "\n\ndataset_overview()"),
M("""
## 2. Chord diagram of chain-pair PAE importance

Each `model_2_ptm_ft4_pae_i_j` feature is the mean predicted aligned error between chain
*i* and chain *j*, so it maps naturally onto a chord between two parts of the complex.
For MHC class I the TCRdock chain order is **0 = HLA, 1 = peptide, 2 = TCRα, 3 = TCRβ**.

Sector colour encodes chain identity; link colour encodes importance (a sequential ramp —
importance is a magnitude with no meaningful midpoint, so a diverging ramp would imply a
polarity that isn't there).
"""),
C(chain_const + "\n\n" + chord_helpers),
C(gini_fn + "\n\ngini_links = chord_importance()"),
M("""
### Read the Gini version with care

Gini importance is accumulated **while the trees are being fitted**, so it reflects what
the model splits on — which is dominated by features that identify *which peptide* a row
is. `pae_0_0` and `pae_0_1` are 83% and 78% determined by peptide identity alone, and the
training peptides have binder rates spanning 0.007 to 1.00, so splitting on peptide
identity is genuinely useful *within the training set*.

The consequence for this figure: its strongest chords are HLA↔peptide, HLA↔HLA and
peptide↔peptide. Read naively that says the model attends to the peptide–HLA interface.
What it actually shows is the peptide-identity shortcut, drawn as anatomy.

The cell below measures something different: for each held-out peptide, shuffle one
feature and record how much AUC is lost. That is what survives on an epitope the model
has never seen. The two rankings correlate at only ρ ≈ 0.24, and the totals differ by
~37× (Gini 0.739 vs permutation 0.020).

**This cell is slow** — it refits a forest per held-out peptide (45 of them).
"""),
C(perm_fn + "\n\nperm_links = chord_permutation()"),
M("""
## Summary

- `gini_links` / `perm_links` hold the from/to/value tables behind the two chord diagrams.
- Quote the **permutation** version for any claim about what the model reads; keep the
  Gini version only to illustrate the peptide-identity confound.
- Cohort sizes in the overview figure are the rows entering each dataset, before the
  leakage removal applied in `0_0_prepare_datasets.ipynb`.
"""),
]

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "stcrpy", "language": "python",
                                   "name": "stcrpy"},
                    "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = "/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/BEAM_comparison/7_summary_figures.ipynb"
Path(out).write_text(json.dumps(nb, indent=1))
print(f"wrote {out}: {len(cells)} cells")
