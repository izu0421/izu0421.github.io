#!/usr/bin/env python
"""
Two summary figures for the paper:

  figures/dataset_overview.pdf        which dataset is used at which pipeline stage,
                                      with cohort sizes and TCR-pHLA binding status
  figures/chord_feature_importance.pdf chain-pair PAE feature importance as a chord
                                      diagram (HLA / peptide / TCRa / TCRb)

Run with the stcrpy env (it has pycirclize):
  /rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/envs/stcrpy/bin/python make_overview_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

# Illustrator-friendly: embed TrueType so text stays editable, never outlined.
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["svg.fonttype"] = "none"

Path("figures").mkdir(exist_ok=True)

# Categorical palette, validated for CVD separation
# (worst normal-vision dE 27.1 >= 15; worst CVD dE 17.5 >= 8).
STATUS = {
    "Known":                   "#3B7EA1",
    "Inferred from TCR motif": "#E8A33D",
    "Unknown":                 "#C1272D",
}
INK, INK_MUTED, GRID = "#1A1A1A", "#5A5A5A", "#CCCCCC"


# ----------------------------------------------------------------------------
# Figure 1 - dataset x pipeline stage
# ----------------------------------------------------------------------------
def dataset_overview():
    # (label, n, binding status). n = rows entering that cohort.
    datasets = [
        ("BEAM-T subset",      5_330,  "Known"),
        ("BEAM-T full",        9_651,  "Known"),
        ("IMMREP22/23",        4_091,  "Known"),
        ("IMMREP25",           2_000,  "Known"),
        ("TCRvdb",               636,  "Known"),
        ("EBV,CMV,Influenza",  36_496, "Inferred from TCR motif"),
        ("SARS-CoV-2",          8_702, "Unknown"),
    ]
    stages = ["Folding benchmark", "Feature selection", "Training",
              "Validation", "Deployment"]
    used = {                                     # stage -> datasets it consumes
        "Folding benchmark": {"BEAM-T subset"},
        "Feature selection": {"BEAM-T full"},
        "Training":          {"BEAM-T full", "IMMREP22/23", "IMMREP25"},
        "Validation":        {"TCRvdb"},
        "Deployment":        {"EBV,CMV,Influenza", "SARS-CoV-2"},
    }

    labels = [d[0] for d in datasets]
    counts = [d[1] for d in datasets]
    status = {d[0]: d[2] for d in datasets}
    nx, ny = len(datasets), len(stages)

    fig = plt.figure(figsize=(7.6, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 2.5], width_ratios=[3.1, 1],
                          hspace=0.06, wspace=0.04)
    ax_bar = fig.add_subplot(gs[0, 0])
    ax_dot = fig.add_subplot(gs[1, 0], sharex=ax_bar)
    ax_leg = fig.add_subplot(gs[:, 1]); ax_leg.axis("off")

    # --- cohort sizes -------------------------------------------------------
    ax_bar.bar(range(nx), counts, width=0.55, color=INK, linewidth=0)
    for i, c in enumerate(counts):
        txt = f"{c/1000:.1f}k" if c >= 1000 else f"{c}"
        ax_bar.text(i, c + max(counts) * 0.04, txt, ha="center", va="bottom",
                    fontsize=8.5, color=INK)
    ax_bar.set_ylim(0, max(counts) * 1.28)
    for s in ("top", "right", "left"):
        ax_bar.spines[s].set_visible(False)
    ax_bar.set_yticks([]); ax_bar.tick_params(bottom=False, labelbottom=False)
    ax_bar.set_ylabel("TCR–pHLA\npairs", fontsize=8.5, color=INK_MUTED, rotation=0,
                      ha="right", va="center", labelpad=26)

    # --- stage x dataset dots ----------------------------------------------
    for x in range(nx):
        for y, st in enumerate(stages):
            if labels[x] in used[st]:
                ax_dot.scatter(x, y, s=190, color=STATUS[status[labels[x]]],
                               zorder=3, linewidths=0)
    ax_dot.set_xticks(range(nx))
    ax_dot.set_xticklabels(labels, rotation=90, fontsize=9, color=INK)
    ax_dot.set_yticks(range(ny))
    ax_dot.set_yticklabels(stages, fontsize=9.5, color=INK)
    ax_dot.set_xlim(-0.6, nx - 0.4); ax_dot.set_ylim(ny - 0.5, -0.5)
    ax_dot.tick_params(length=0)
    for s in ax_dot.spines.values():
        s.set_edgecolor(INK); s.set_linewidth(0.9)
    ax_dot.set_axisbelow(True)
    ax_dot.grid(True, color=GRID, linewidth=0.5, alpha=0.6)

    # --- legend -------------------------------------------------------------
    handles = [Line2D([], [], marker="o", linestyle="none", markersize=9,
                      markerfacecolor=c, markeredgecolor="none", label=k)
               for k, c in STATUS.items()]
    leg = ax_leg.legend(handles=handles, title="TCR–pHLA\nbinding", loc="center left",
                        frameon=False, fontsize=9, labelspacing=1.1,
                        handletextpad=0.7, borderpad=0)
    leg.get_title().set_fontsize(10); leg.get_title().set_color(INK)
    for t in leg.get_texts():
        t.set_color(INK)

    fig.savefig("figures/dataset_overview.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/dataset_overview.pdf")
    print(f"   {nx} datasets x {ny} stages | total pairs {sum(counts):,}")


# ----------------------------------------------------------------------------
# Figure 2 - chord diagram of chain-pair PAE importance
# ----------------------------------------------------------------------------
# TCRdock chain order for MHC class I: 0 = HLA, 1 = peptide, 2 = TCRa, 3 = TCRb
CHAIN = {"0": "HLA", "1": "Peptide", "2": "TCRα", "3": "TCRβ"}
SECTOR_COLOR = {"HLA": "#F4B183", "Peptide": "#1F3864",
                "TCRα": "#8B2735", "TCRβ": "#9DC3E6"}


def _chord(ch, out, title, cbar_label, cmap_name="viridis"):
    """Chord diagram: sector colour = chain identity, link colour = magnitude."""
    from pycirclize import Circos
    from pycirclize.parser import Matrix
    import matplotlib.cm as cm
    from matplotlib.colors import Normalize

    vmin, vmax = ch.value.min(), ch.value.max()
    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = cm.get_cmap(cmap_name)
    if cmap_name.endswith("_r") and cmap_name.startswith("magma"):
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list(
            "magma_r_trunc", cmap(np.linspace(0.08, 0.86, 256)))
    # one colour per link, by its importance
    link_cmap = [(r["from"], r["to"], cmap(norm(r["value"]))) for _, r in ch.iterrows()]

    matrix = Matrix.parse_fromto_table(ch)
    circos = Circos.initialize_from_matrix(
        matrix,
        space=20,
        cmap=SECTOR_COLOR,
        link_cmap=link_cmap,
        ticks_interval=None,                 # the reference has no numeric ticks
        label_kws=dict(size=12, r=108, color=INK),
        link_kws=dict(direction=1, ec="white", lw=0.4, alpha=0.85),
    )
    fig = circos.plotfig()
    ax = fig.axes[0]
    ax.set_title(title, fontsize=10, color=INK, pad=14)

    cax = fig.add_axes([0.32, -0.075, 0.36, 0.022])   # below the sector labels
    cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                      orientation="horizontal")
    cb.set_label(cbar_label, fontsize=9, color=INK, labelpad=5)
    cb.set_ticks([vmin, vmax]); cb.set_ticklabels(["min", "max"])
    cb.ax.tick_params(labelsize=8, colors=INK, length=0)
    cb.outline.set_visible(False)

    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def _to_chord_table(series):
    """feature-importance Series -> from/to/value over the chain-pair PAE blocks."""
    df = series.rename("value").reset_index().rename(columns={"index": "feature"})
    m = df["feature"].str.contains(r"pae_\d_\d", na=False)
    ch = df[m].copy()
    ij = ch["feature"].str.extract(r"pae_(\d)_(\d)")
    ch["from"], ch["to"] = ij[0].map(CHAIN), ij[1].map(CHAIN)
    return ch[["from", "to", "value"]].reset_index(drop=True)


def chord_importance(prefix="dt_out/res_af2_v4_allimmrep"):
    """Gini importance - what the trees split on."""
    imp = pd.read_csv(f"{prefix}.importances.csv", index_col=0)
    ch = _to_chord_table(imp.mean(axis=0))
    print(f"\nGini: {len(ch)} links, total {ch.value.sum():.3f}")
    print(ch.sort_values("value", ascending=False).head(5).to_string(index=False))
    _chord(ch, "figures/chord_feature_importance.pdf",
           "Chain-pair PAE importance (Gini)", "Feature importance")
    return ch


def chord_permutation(prefix="dt_out/res_af2_v4_allimmrep",
                      pool="dt/training_pool.tsv", n_repeat=5, seed=0):
    """Permutation importance on HELD-OUT peptides - what actually generalises.

    Gini importance is computed while fitting, so it is dominated by features that
    identify WHICH peptide a row is (pae_0_0 / pae_0_1 are >78% determined by peptide
    identity). This instead permutes each feature on a peptide the model never saw and
    measures the AUC lost - the two rankings correlate at only rho ~ 0.24.
    """
    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    feats = json.load(open(f"{prefix}.meta.json"))["features"]
    df = pd.read_csv(pool, sep="\t")
    elig = [p for p, g in df.groupby("peptide")["positive"]
            if g.nunique() == 2 and len(g) >= 30 and min(g.sum(), (g == 0).sum()) >= 5]
    print(f"\npermutation importance over {len(elig)} held-out peptides ...")

    drops = {f: [] for f in feats}
    for pep in elig:
        tr, te = df[df.peptide != pep], df[df.peptide == pep]
        rf = RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                    n_jobs=-1, random_state=0).fit(tr[feats], tr.positive)
        base = roc_auc_score(te.positive, rf.predict_proba(te[feats])[:, 1])
        for f in feats:
            X = te[feats].copy(); vals = X[f].to_numpy().copy(); got = []
            for _ in range(n_repeat):
                rng.shuffle(vals); X[f] = vals
                got.append(roc_auc_score(te.positive, rf.predict_proba(X)[:, 1]))
            drops[f].append(base - np.mean(got))
    perm = pd.Series({f: np.mean(v) for f, v in drops.items()})
    ch = _to_chord_table(perm.clip(lower=0))     # negative = model is better without it
    print(f"permutation: {len(ch)} links, total {ch.value.sum():.4f}")
    print(_to_chord_table(perm).sort_values("value", ascending=False).head(5).to_string(index=False))
    _chord(ch, "figures/chord_feature_importance_permutation.pdf",
           "Chain-pair PAE importance (permutation, held-out peptides)",
           "AUC lost when shuffled", cmap_name="magma_r")
    return ch


if __name__ == "__main__":
    dataset_overview()
    chord_importance()
    chord_permutation()
