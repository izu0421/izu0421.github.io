import json
NB="2_4_atlas_sarscov2_prediction.ipynb"
cells=[]
def md(s): cells.append({"cell_type":"markdown","metadata":{},"source":s.strip("\n").split("\n")})
def code(s): cells.append({"cell_type":"code","execution_count":None,"metadata":{},"outputs":[],"source":s.strip("\n").split("\n")})

md(r"""
# Atlas TCRs neighbouring known SARS-CoV-2 binders - TCRdist search

Takes every paired-chain TCR in `tcellatlas.h5ad` (3.69M cells) and asks which of them sit
within **paired TCRdist < 35** of a TCR that the functional screen scored **positive** for
one of the two SARS-CoV-2 epitopes. This is a sequence-only search: no structures are
folded and the RF model is not used.

Why TCRdist rather than exact matching: requiring an identical CDR3a + CDR3b pair finds
only 12 of the 806 screened SARS-CoV-2 TCRs in the atlas, because YLQ/TTD repertoires are
largely private. A distance threshold recovers the near-neighbours of known binders, which
is what a convergent-specificity argument actually needs.

Three things to keep attached to the output:

1. **The threshold is strict and the yield is small.** 117 atlas TCRs of 1,227,591 clear
   TCRdist < 35 (0.0095%). Loosening to < 50 gives 253 and < 100 gives 2,724, so the hit
   count is highly threshold-sensitive - report the threshold with any number.

2. **Proximity is a hypothesis, not a measurement.** A TCR 20 units from a known binder is
   a plausible candidate for the same specificity, not a demonstrated binder. Nothing here
   is experimentally or structurally validated.

3. **1.16% of atlas TCRs are excluded** because their V/J genes are absent from tcrdist3's
   human reference. That is a different, stricter database than the TCRdock germline set
   used elsewhere in this repo, so the drop count differs from the 13 seen in the folding
   pipeline.
""")

code(r"""
from pathlib import Path
import warnings

import h5py
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ATLAS = Path("/home/yzy21/rfs/rfs-teichlab-nfs-iCNyzSAaucw/lmd76/code_hpc/data/tcellatlas.h5ad")
TTD   = Path("ttd_gil_ylq_nlv_glc_01-10-2026_TCRvdb.csv")
PANEL = Path("table.tsv")
OUT   = Path("dt_out/atlas_sarscov2")
OUT.mkdir(parents=True, exist_ok=True)

TCRDIST_CUTOFF = 35     # paired: alpha + beta
CHUNK = 50_000          # atlas rows per TCRrep call
""")

md("## 1. The query set: screened SARS-CoV-2 binders")

code(r"""
panel = pd.read_csv(PANEL, sep="\t")
COVID_EPITOPES = panel.loc[panel["Organism"].str.contains("SARS", case=False), "Epitope"].tolist()
print("SARS-CoV-2 epitopes:", COVID_EPITOPES)

ttd = pd.read_csv(TTD, low_memory=False)
assert (ttd[["pos", "neg", "ambiguous"]].sum(axis=1) == 1).all(), "labels are not one-hot"

query = ttd[ttd.epitope_aa.isin(COVID_EPITOPES) & (ttd.pos == 1)].copy()
print(f"positive SARS-CoV-2 TCRs in the screen: {len(query)}")
print(query.groupby("epitope_aa").size().to_string())
""")

code(r"""
# tcrdist3 column names; its reference uses TRAV14/DV4*01, the screen writes TRAV14_DV4*01
TD_COLS = ["v_a_gene", "j_a_gene", "cdr3_a_aa", "v_b_gene", "j_b_gene", "cdr3_b_aa", "count"]

query = query.rename(columns={
    "TRAV_IMGT": "v_a_gene", "TRAJ_IMGT": "j_a_gene", "cdr3_alpha_aa": "cdr3_a_aa",
    "TRBV_IMGT": "v_b_gene", "TRBJ_IMGT": "j_b_gene", "cdr3_beta_aa": "cdr3_b_aa",
})
for c in ["v_a_gene", "v_b_gene"]:
    query[c] = query[c].str.replace(r"_(DV\d+)", r"/\1", regex=True)
query["count"] = 1
query[TD_COLS].head(3)
""")

md("""
## 2. Atlas TCRs

`vj_*` is the **alpha** chain, `vdj_*` is the **beta** chain. Missing values are the literal
string `"nan"`. Read `obs` through h5py: `anndata.read_h5ad(backed="r")` takes ~443 s to
open this file, against a few seconds for the categorical groups directly.
""")

code(r"""
OBS_COLS = ["vj_aa", "vj_v", "vj_j", "vdj_aa", "vdj_v", "vdj_j",
            "pathogen", "disease", "donor_id"]

def read_obs_categorical(path: Path, columns):
    with h5py.File(path, "r") as f:
        obs = f["obs"]
        out = {}
        for name in columns:
            g = obs[name]
            cats = np.array([c.decode() if isinstance(c, bytes) else c
                             for c in g["categories"][:]], dtype=object)
            out[name] = pd.Categorical.from_codes(g["codes"][:], cats)
    df = pd.DataFrame(out)
    for c in df.columns:
        df[c] = df[c].astype(object)
    return df.replace("nan", np.nan)

obs = read_obs_categorical(ATLAS, OBS_COLS)
KEY6 = ["vj_aa", "vj_v", "vj_j", "vdj_aa", "vdj_v", "vdj_j"]
paired = obs.dropna(subset=KEY6)
print(f"{len(obs):,} cells -> {len(paired):,} with both chains and all four V/J genes")
""")

code(r"""
# Aggregate to one row per TCR BEFORE filtering on pathogen: 6,824 TCRs appear under more
# than one pathogen label, and dedup-then-filter would drop those whose first-seen cell
# carried a different label (it moves the SARS-CoV-2 count by 1,140).
tcr = (paired.groupby(KEY6, observed=True)
             .agg(n_cells=("pathogen", "size"), n_donors=("donor_id", "nunique"))
             .reset_index())
covid_keys = set(map(tuple, paired.loc[paired["pathogen"] == "SARS-CoV-2", KEY6].values))
tcr["in_covid"] = [tuple(r) in covid_keys for r in tcr[KEY6].values]
print(f"distinct paired TCRs: {len(tcr):,}  (seen in a SARS-CoV-2 sample: {int(tcr.in_covid.sum()):,})")
""")

code(r"""
# The atlas writes TRAV/DV genes bare-concatenated (TRAV14DV4*01) - a third convention
# beyond the "/DV" and "_DV" forms. The regex in ../tcrdock/preprocess_ylq_glc_validation.py
# (`_(DV\d+)`) matches none of them. The lookbehind below is idempotent on names that
# already carry the slash.
atlas = tcr.rename(columns={
    "vj_aa": "cdr3_a_aa", "vj_v": "v_a_gene", "vj_j": "j_a_gene",
    "vdj_aa": "cdr3_b_aa", "vdj_v": "v_b_gene", "vdj_j": "j_b_gene",
}).copy()
for c in ["v_a_gene", "v_b_gene"]:
    before = atlas[c].copy()
    atlas[c] = atlas[c].str.replace(r"(?<=[0-9])(DV[0-9]+)", r"/\1", regex=True)
    print(f"  {c}: repaired {int((atlas[c] != before).sum()):,} bare-concatenated DV names")
atlas["count"] = 1
""")

md("## 3. TCRdist")

code(r"""
from tcrdist.repertoire import TCRrep

ref = TCRrep(cell_df=query[TD_COLS].copy(), organism="human", chains=["alpha", "beta"],
             deduplicate=False, compute_distances=False)

# tcrdist3 ships its own germline reference; genes outside it cannot be scored at all
known = set(ref.all_genes["human"].keys())
usable = (atlas.v_a_gene.isin(known) & atlas.j_a_gene.isin(known)
          & atlas.v_b_gene.isin(known) & atlas.j_b_gene.isin(known))
print(f"dropping {int((~usable).sum()):,} atlas TCRs ({(~usable).mean():.3%}) "
      f"whose genes are absent from tcrdist3's reference")
atlas = atlas[usable].reset_index(drop=True)
print(f"{len(atlas):,} atlas TCRs enter the search against {len(ref.clone_df)} binders")
""")

code(r"""
# Rectangular distances in chunks, keeping only the nearest binder per atlas TCR.
# The full matrix would be len(atlas) x len(query); only the row minimum is needed.
import time

nearest_d = np.full(len(atlas), 10**6, dtype=np.int32)
nearest_i = np.zeros(len(atlas), dtype=np.int32)

t0 = time.time()
for start in range(0, len(atlas), CHUNK):
    sub = atlas.iloc[start:start + CHUNK]
    tr = TCRrep(cell_df=sub[TD_COLS].copy(), organism="human", chains=["alpha", "beta"],
                deduplicate=False, compute_distances=False)
    tr.compute_rect_distances(df=tr.clone_df, df2=ref.clone_df, store=False)
    D = tr.rw_alpha + tr.rw_beta          # paired distance = alpha + beta
    nearest_d[start:start + len(sub)] = D.min(axis=1)
    nearest_i[start:start + len(sub)] = D.argmin(axis=1)
print(f"searched {len(atlas):,} x {len(ref.clone_df)} in {time.time() - t0:.0f}s")

q = query.reset_index(drop=True)
atlas["tcrdist_min"]     = nearest_d
atlas["nearest_tcr_id"]  = q.tcr_id.values[nearest_i]
atlas["nearest_epitope"] = q.epitope_aa.values[nearest_i]
atlas["nearest_cdr3a"]   = q.cdr3_a_aa.values[nearest_i]
atlas["nearest_cdr3b"]   = q.cdr3_b_aa.values[nearest_i]
""")

md("## 4. Matches")

code(r"""
for thr in (25, TCRDIST_CUTOFF, 50, 75, 100, 150):
    n = int((atlas.tcrdist_min < thr).sum())
    mark = "  <- cutoff" if thr == TCRDIST_CUTOFF else ""
    print(f"  paired TCRdist < {thr:3d}: {n:7,} atlas TCRs ({n / len(atlas):.4%}){mark}")
""")

code(r"""
matches = atlas[atlas.tcrdist_min < TCRDIST_CUTOFF].sort_values("tcrdist_min").copy()
print(f"matches at < {TCRDIST_CUTOFF}: {len(matches)}")
print(f"  by nearest epitope : {dict(matches.nearest_epitope.value_counts())}")
print(f"  from a COVID sample: {int(matches.in_covid.sum())} / {len(matches)}")
print(f"  exact (distance 0) : {int((matches.tcrdist_min == 0).sum())}")
print(f"  distance           : min={matches.tcrdist_min.min()} "
      f"median={int(matches.tcrdist_min.median())} max={matches.tcrdist_min.max()}")
print(f"  atlas cells covered: {int(matches.n_cells.sum()):,} across {int(matches.n_donors.sum())} donor-slots")
print(f"  distinct binders hit: {matches.nearest_tcr_id.nunique()} of {len(query)}")
""")

code(r"""
SHOW = ["cdr3_a_aa", "v_a_gene", "cdr3_b_aa", "v_b_gene", "tcrdist_min",
        "nearest_epitope", "nearest_cdr3a", "nearest_cdr3b", "n_cells", "n_donors", "in_covid"]
matches[SHOW].head(20)
""")

code(r"""
out_path = OUT / f"atlas_tcrdist_matches_lt{TCRDIST_CUTOFF}.tsv"
matches[SHOW + ["nearest_tcr_id"]].to_csv(out_path, sep="\t", index=False)
print(f"wrote {len(matches)} matches -> {out_path}")
""")

md("""
## 5. Distance distribution

The left panel shows where the cutoff sits on the full distribution; note the log scale -
the overwhelming majority of atlas TCRs are far from any known binder. The right panel
breaks the matches down by which epitope's binder they are closest to.
""")

code(r"""
import matplotlib
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 9,
                            "axes.spines.top": False, "axes.spines.right": False})
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))

ax = axes[0]
ax.hist(atlas.tcrdist_min, bins=np.arange(0, 320, 5), color="#4C72B0", edgecolor="none")
ax.axvline(TCRDIST_CUTOFF, color="#C44E52", lw=1.5, ls="--",
           label=f"cutoff {TCRDIST_CUTOFF} ({len(matches)} TCRs)")
ax.set_yscale("log")
ax.set_xlabel("paired TCRdist to nearest known binder")
ax.set_ylabel("atlas TCRs (log)")
ax.set_title("All atlas TCRs", fontsize=10)
ax.legend(fontsize=8, frameon=False)

ax = axes[1]
COLORS = {"YLQPRTFLL": "#DD8452", "TTDPSFLGRY": "#55A868"}
bins = np.arange(0, TCRDIST_CUTOFF + 3, 3)
for ep, sub in matches.groupby("nearest_epitope"):
    ax.hist(sub.tcrdist_min, bins=bins, alpha=.75, color=COLORS.get(ep, "#8172B3"),
            label=f"{ep}  (n={len(sub)})", edgecolor="white", linewidth=.5)
ax.set_xlabel("paired TCRdist"); ax.set_ylabel("matched atlas TCRs")
ax.set_title(f"Matches below {TCRDIST_CUTOFF}", fontsize=10)
ax.legend(fontsize=8, frameon=False)

plt.tight_layout()
plt.savefig("figures/atlas_tcrdist_to_covid_binders.pdf", bbox_inches="tight")
plt.show()
""")

md("""
## Summary

- `query` - the screened SARS-CoV-2 TCRs labelled positive (the search targets).
- `atlas`  - every usable atlas TCR with `tcrdist_min` and its nearest binder.
- `matches` - the atlas TCRs within the cutoff, written to `dt_out/atlas_sarscov2/`.

These are candidates by sequence proximity only. To take them further they would need
folding with TCRdock and scoring with the RF ensemble, as in `2_3`.
""")

nb={"cells":cells,
    "metadata":{"kernelspec":{"display_name":"cell2tcr","language":"python","name":"cell2tcr"},
                "language_info":{"name":"python","version":"3.10"}},
    "nbformat":4,"nbformat_minor":5}
for c in nb["cells"]:
    s=c["source"]; c["source"]=[l+"\n" for l in s[:-1]]+[s[-1]]
json.dump(nb,open(NB,"w"),indent=1)
print(f"wrote {NB}: {len(cells)} cells")
