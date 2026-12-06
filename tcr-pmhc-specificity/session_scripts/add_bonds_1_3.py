import json, shutil
SP = "/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad"
NB = "1_3_analysis_biophys_by_peptide.ipynb"
shutil.copy(NB, f"{SP}/1_3_prebonds_backup.ipynb")
nb = json.load(open(NB))
cells = nb["cells"]
src = lambda i: "".join(cells[i]["source"])
def setc(i, s):
    cells[i]["source"] = s.strip("\n")
    cells[i]["outputs"] = []
    cells[i]["execution_count"] = None

# --- intro: mention the third family -----------------------------------------
setc(0, src(0).replace(
    "# Biophysical features, analysed **by peptide**: PAE-derived vs PyRosetta",
    "# Biophysical features, analysed **by peptide**: PAE vs PyRosetta vs interface bonds",
).replace(
    "By-peptide version of `1_1_analysis_biophys.ipynb`.",
    "By-peptide version of `1_1_analysis_biophys.ipynb`, extended with a third feature family:\n"
    "**interface bond counts** (`n_bonds_*`, `n_hbond_*`, `n_saltbridge_*`, `n_hydrophobic_*`)\n"
    "computed by `9_2_BEAM_bond_counts.py` using the same STCRpy definition as\n"
    "`9_0_contacts_analysis.ipynb`, so they are comparable to the SARS-CoV-2 numbers.",
))

# --- load + join the bond counts ---------------------------------------------
setc(3, '''
df = pd.read_csv("dt/combined_df_merged_stats_pyrosetta_BEAM2.csv")
df["positive"] = (df["type"] == "binder").astype(int)

# --- interface bond counts (from 9_2_BEAM_bond_counts.py) ---------------------
# Structures come from the TCRdock rerun combined_BEAM_with_inSilicoNegatives_11Feb2026;
# the alphafold_BEAM_run*_Feb2025 PDBs this table points at no longer exist.
# Rows whose structure failed in STCRpy are dropped rather than zero-filled, so that
# "not measured" is never mistaken for "no bonds".
bonds = pd.read_csv("dt/BEAM_bond_counts.csv")
bond_ok = bonds["error"].isna() | (bonds["error"].astype(str).str.strip() == "")
bond_features = [c for c in bonds.columns if c.startswith("n_")]
print(f"bond structures: {len(bonds)} | usable: {int(bond_ok.sum())} "
      f"| failed in STCRpy: {int((~bond_ok).sum())}")

n_before = len(df)
df = df.merge(bonds.loc[bond_ok, ["file_name"] + bond_features], on="file_name", how="inner")
print(f"biophys rows {n_before} -> {len(df)} after joining bonds ({len(df)/n_before:.1%} kept)")

df["type"].value_counts()
''')

# --- feature groups ----------------------------------------------------------
setc(4, '''
# PAE-derived features: overall pMHC-TCR PAE, overall model PAE, per chain-pair blocks
pae_features = [c for c in df.columns if "pae" in c.lower()]

# PyRosetta interface/energetics features
pyrosetta_features = [c for c in df.columns if c.startswith("pyrosetta_")]

# Interface bond counts, peptide-centric (P is the ligand; M/A/B = MHC, TRA, TRB)
#   n_bonds_<chain>        all peptide contacts with that chain
#   n_<subtype>_<chain>    split into saltbridge / hbond / hydrophobic
bond_features = [c for c in df.columns if c.startswith("n_") and c in set(bond_features)]
bond_features = [c for c in bond_features if df[c].std() > 0]   # drop constant columns

for nm, fs in [("PAE", pae_features), ("PyRosetta", pyrosetta_features),
               ("Bonds", bond_features)]:
    print(f"{nm} features ({len(fs)}):")
    print(" ", fs, "\\n")
''')

# --- ALL_FEATURES must include bonds -----------------------------------------
setc(7, src(7).replace(
    'ALL_FEATURES = pae_features + pyrosetta_features',
    'ALL_FEATURES = pae_features + pyrosetta_features + bond_features'))

# --- eta plot palette: 3 groups ----------------------------------------------
setc(8, src(8).replace(
    'eta["group"] = ["pae" if f in pae_features else "pyrosetta" for f in eta.index]',
    'def _grp(f):\n'
    '    return "pae" if f in pae_features else ("pyrosetta" if f in pyrosetta_features else "bonds")\n'
    'eta["group"] = [_grp(f) for f in eta.index]'
).replace(
    'palette={"pae": "#4C72B0", "pyrosetta": "#DD8452"}',
    'palette=GROUP_COLORS'
).replace(
    "eta = (pd.Series",
    'GROUP_COLORS = {"pae": "#4C72B0", "pyrosetta": "#DD8452", "bonds": "#55A868"}\n\n'
    "eta = (pd.Series"
))

# --- univariate: add the bond family -----------------------------------------
setc(10, src(10).replace(
    '''sum_pae, pp_pae = univariate_by_peptide(df, pae_features, "pae")
sum_pyro, pp_pyro = univariate_by_peptide(df, pyrosetta_features, "pyrosetta")

summary = (pd.concat([sum_pae, sum_pyro], ignore_index=True)''',
    '''sum_pae, pp_pae = univariate_by_peptide(df, pae_features, "pae")
sum_pyro, pp_pyro = univariate_by_peptide(df, pyrosetta_features, "pyrosetta")
sum_bond, pp_bond = univariate_by_peptide(df, bond_features, "bonds")

summary = (pd.concat([sum_pae, sum_pyro, sum_bond], ignore_index=True)'''
).replace(
    'per_peptide_aucs = pd.concat([pp_pae, pp_pyro], axis=1)',
    'per_peptide_aucs = pd.concat([pp_pae, pp_pyro, pp_bond], axis=1)'))

# --- best-feature panel: 3 families ------------------------------------------
setc(12, '''
# per-peptide spread for the best feature in each family
best = (summary.sort_values("auc_within", ascending=False)
               .groupby("group").head(1).set_index("group"))
groups = [g for g in ["pae", "pyrosetta", "bonds"] if g in best.index]
fig, axes = plt.subplots(1, len(groups), figsize=(5.5 * len(groups), 4.5), sharey=True)
axes = np.atleast_1d(axes)
for ax, grp in zip(axes, groups):
    feat = best.loc[grp, "feature"]
    vals = per_peptide_aucs[feat].dropna().sort_values()
    sns.barplot(x=vals.values, y=vals.index, ax=ax, color=GROUP_COLORS[grp])
    ax.axvline(0.5, color="grey", linestyle="--", linewidth=1)
    ax.axvline(vals.mean(), color="darkred", linewidth=1.5, label=f"mean {vals.mean():.3f}")
    ax.set_title(f"{feat}\\n({grp})")
    ax.set_xlabel("AUC within peptide")
    ax.legend()
plt.tight_layout()
plt.savefig("figures/by_peptide_best_feature_per_peptide.pdf", bbox_inches="tight")
plt.show()
''')

# --- multivariate: add bonds as its own feature set ---------------------------
setc(18, src(18).replace(
    '''feature_sets = {
    "pae": pae_features,
    "pyrosetta": pyrosetta_features,
    "combined": ALL_FEATURES,
}''',
    '''feature_sets = {
    "pae": pae_features,
    "pyrosetta": pyrosetta_features,
    "bonds": bond_features,
    "combined": ALL_FEATURES,
}'''))

# --- colours for the 4 sets --------------------------------------------------
setc(19, src(19).replace(
    'colors = {"pae": "#4C72B0", "pyrosetta": "#DD8452", "combined": "#55A868"}',
    'colors = {"pae": "#4C72B0", "pyrosetta": "#DD8452", "bonds": "#55A868",\n'
    '          "combined": "#8172B3"}'))

# --- importance panel: 4 sets ------------------------------------------------
setc(20, '''
n = len(results)
fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5.5))
for ax, (name, res) in zip(np.atleast_1d(axes), results.items()):
    imp = res["importances"]
    sns.barplot(x=imp.values, y=imp.index, ax=ax, color=colors[name])
    ax.set_title(f"{name} - mean Gini importance across LOPO folds")
    ax.set_xlabel("Importance"); ax.set_ylabel("")
plt.tight_layout()
plt.savefig("figures/by_peptide_feature_importance.pdf", bbox_inches="tight")
plt.show()
''')

# --- permutation plot palette ------------------------------------------------
setc(22, src(22).replace(
    'palette=["#4C72B0" if f in pae_features else "#DD8452" for f in o]',
    'palette=[GROUP_COLORS[_grp(f)] for f in o]'))

# --- section 5 ordering ------------------------------------------------------
setc(24, src(24).replace(
    'cv_order = ["pyrosetta", "pae", "combined"]',
    'cv_order = ["pyrosetta", "bonds", "pae", "combined"]'))

# --- summary -----------------------------------------------------------------
setc(25, src(25).replace(
    "- `peptide_table` / `eta` (section 1)",
    "- Three feature families are compared: **PAE**, **PyRosetta** and **interface bonds**.\n"
    "- `peptide_table` / `eta` (section 1)"))

json.dump(nb, open(NB, "w"), indent=1)
print(f"patched {NB}")
