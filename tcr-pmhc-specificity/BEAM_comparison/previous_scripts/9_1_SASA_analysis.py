#!/usr/bin/env python
# coding: utf-8

# In[31]:


# Import Required Libraries
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
import re
import seaborn as sns
import matplotlib.pyplot as plt


# In[32]:


df = pd.read_csv("dt_out/sars_cov2_analysis/SARS_CoV_2_enriched_interim_analysis2_w_pae_w_prediction_bonds.csv")


# In[33]:


from Bio.PDB import Chain as PDBChain

def split_to_pmhc_tcr_chains(
    pdb_path: str,
    chain_seq: str,
    chain_ids: Optional[List[str]] = None,
    chain_labels: Optional[List[str]] = None,
) -> "Bio.PDB.Structure.Structure":
    """
    Split a single-chain PDB (TCRdock convention: all residues in chain A)
    into separate chains based on the '/'-separated chain sequences.

    Default order expected in chain_seq: MHC / peptide / TRA / TRB
    Default output chain IDs: M / P / A / B
    """
    from Bio.PDB import PDBParser

    sequences = chain_seq.split("/")
    lengths = [len(s) for s in sequences]
    n = len(lengths)

    if chain_ids is None:
        default_ids = ["M", "P", "A", "B"]
        chain_ids = default_ids[:n] if n <= 4 else [str(i) for i in range(n)]
    if chain_labels is None:
        default_labels = ["MHC", "peptide", "TRA", "TRB"]
        chain_labels = default_labels[:n] if n <= 4 else [f"chain{i}" for i in range(n)]

    if len(chain_ids) != n:
        raise ValueError(f"chain_ids length {len(chain_ids)} != number of chain segments {n}")

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("input", pdb_path)
    model = structure[0]

    all_residues = list(model.get_residues())
    total = sum(lengths)
    if len(all_residues) != total:
        raise ValueError(
            f"PDB has {len(all_residues)} residues but chain_seq encodes {total} "
            f"(per-chain: {dict(zip(chain_labels, lengths))}). "
            "Ensure chain_seq matches this PDB."
        )

    for old_chain in list(model.get_chains()):
        model.detach_child(old_chain.id)

    offset = 0
    for cid, length in zip(chain_ids, lengths):
        new_chain = PDBChain.Chain(cid)
        model.add(new_chain)
        for residue in all_residues[offset : offset + length]:
            new_chain.add(residue)
        offset += length

    return structure


# In[34]:


from typing import Any
from Bio.PDB import PDBParser, PDBIO, Select
import freesasa
import tempfile
import os


class ChainSelect(Select):
    def __init__(self, allowed_chains):
        self.allowed_chains = set(allowed_chains)

    def accept_chain(self, chain):
        return 1 if chain.id in self.allowed_chains else 0


def calculate_sasa_per_chain(pdb_path: str) -> Dict[str, float]:
    """
    Calculate SASA per chain using freesasa.calcBioPDB.

    Returns
    -------
    Dict[str, float]
        Chain ID -> total SASA (Å²).
    """
    parser = PDBParser(QUIET=True)
    bio_structure = parser.get_structure("input", str(pdb_path))
    result, _ = freesasa.calcBioPDB(bio_structure)
    residue_areas = result.residueAreas()
    return {
        chain_id: float(sum(r.total for r in residues.values()))
        for chain_id, residues in residue_areas.items()
    }


def calculate_total_sasa(pdb_path: str) -> float:
    parser = PDBParser(QUIET=True)
    bio_structure = parser.get_structure("input", str(pdb_path))
    result, _ = freesasa.calcBioPDB(bio_structure)
    return float(result.totalArea())


def calculate_sasa_difference_from_single_chain_pdb(
    pdb_path: str,
    chain_seq: str,
    chain_ids: Optional[List[str]] = None,
    chain_labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Calculate grouped and interface SASA for TCR vs peptide-MHC.

    Groups:
      - pMHC = M + P   (calculated as isolated complex)
      - TCR  = A + B   (calculated as isolated complex)

    Interface/buried SASA = SASA(pMHC_alone) + SASA(TCR_alone) - SASA(full complex)
    """
    structure = split_to_pmhc_tcr_chains(pdb_path, chain_seq, chain_ids, chain_labels)

    fh_complex = tempfile.NamedTemporaryFile(suffix=".pdb", delete=False)
    fh_pmhc = tempfile.NamedTemporaryFile(suffix=".pdb", delete=False)
    fh_tcr = tempfile.NamedTemporaryFile(suffix=".pdb", delete=False)
    tmp_complex, tmp_pmhc, tmp_tcr = fh_complex.name, fh_pmhc.name, fh_tcr.name
    fh_complex.close(); fh_pmhc.close(); fh_tcr.close()

    try:
        io = PDBIO()
        io.set_structure(structure)
        io.save(tmp_complex)
        io.save(tmp_pmhc, select=ChainSelect({"M", "P"}))
        io.save(tmp_tcr, select=ChainSelect({"A", "B"}))

        sasa_dict = calculate_sasa_per_chain(tmp_complex)
        pmhc_sasa = float(sasa_dict.get("M", 0.0) + sasa_dict.get("P", 0.0))
        tcr_sasa = float(sasa_dict.get("A", 0.0) + sasa_dict.get("B", 0.0))

        complex_total_sasa = calculate_total_sasa(tmp_complex)
        pmhc_unbound_sasa = calculate_total_sasa(tmp_pmhc)
        tcr_unbound_sasa = calculate_total_sasa(tmp_tcr)

        buried_sasa = pmhc_unbound_sasa + tcr_unbound_sasa - complex_total_sasa
        interface_sasa = 0.5 * buried_sasa

        return {
            "sasa_M": float(sasa_dict.get("M", 0.0)),
            "sasa_P": float(sasa_dict.get("P", 0.0)),
            "sasa_A": float(sasa_dict.get("A", 0.0)),
            "sasa_B": float(sasa_dict.get("B", 0.0)),
            "sasa_pMHC": pmhc_sasa,
            "sasa_TCR": tcr_sasa,
            "sasa_difference": abs(pmhc_sasa - tcr_sasa),
            "sasa_ratio": tcr_sasa / pmhc_sasa if pmhc_sasa > 0 else 0.0,
            "sasa_complex_total": complex_total_sasa,
            "sasa_pMHC_unbound": pmhc_unbound_sasa,
            "sasa_TCR_unbound": tcr_unbound_sasa,
            "sasa_buried_tcr_pmhc": buried_sasa,
            "sasa_interface_tcr_pmhc": interface_sasa,
        }

    finally:
        for tmp_path in [tmp_complex, tmp_pmhc, tmp_tcr]:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)


# In[35]:


# --- Quick test on one row before running the full loop ---
test_row = df[df['model_pdbfile'].notna() & df['target_chainseq'].notna()].iloc[0]
test_result = calculate_sasa_difference_from_single_chain_pdb(
    pdb_path=str(test_row['model_pdbfile']),
    chain_seq=str(test_row['target_chainseq']),
)
print("Test passed. Result:")
for k, v in test_result.items():
    print(f"  {k}: {v:.2f}")


# In[ ]:


# Initialize SASA columns
sasa_columns = [
    "sasa_M", "sasa_P", "sasa_A", "sasa_B",
    "sasa_pMHC", "sasa_TCR",
    "sasa_difference", "sasa_ratio",
    "sasa_complex_total",
    "sasa_pMHC_unbound", "sasa_TCR_unbound",
    "sasa_buried_tcr_pmhc", "sasa_interface_tcr_pmhc",
]
df[sasa_columns] = 0.0

failed_rows = []
processed_rows = 0

for idx, row in df.iterrows():
    pdb_path = row["model_pdbfile"]
    chain_seq = row["target_chainseq"]

    if pd.isna(pdb_path) or pd.isna(chain_seq):
        failed_rows.append((idx, "missing model_pdbfile or target_chainseq"))
        continue

    try:
        sasa_result = calculate_sasa_difference_from_single_chain_pdb(
            pdb_path=str(pdb_path),
            chain_seq=str(chain_seq),
        )
        for col, val in sasa_result.items():
            df.at[idx, col] = float(val)
        processed_rows += 1

    except Exception as e:
        failed_rows.append((idx, str(e)))

print("Processed rows:", processed_rows)
print("Failed rows:", len(failed_rows))
if failed_rows:
    print("First 10 failures:", failed_rows[:10])

df[sasa_columns].head(3)


# In[ ]:


df.to_csv("dt_out/sars_cov2_analysis/SARS_CoV_2_enriched_interim_analysis2_w_pae_w_prediction_sasa.csv", index=False)
print("SASA analysis saved to: dt_out/sars_cov2_analysis/SARS_CoV_2_enriched_interim_analysis2_w_pae_w_prediction_sasa.csv")


# In[ ]:


df.head()


# In[ ]:


fig = plt.figure(figsize=(14, 4))

ax1 = plt.subplot(131)
sns.violinplot(data=df, x='threshold', y='sasa_M', ax=ax1)
ax1.set_title('SASA: MHC Chain (M)')
ax1.set_ylabel('SASA (Ų)')

ax2 = plt.subplot(132)
sns.violinplot(data=df, x='threshold', y='sasa_P', ax=ax2)
ax2.set_title('SASA: Peptide Chain (P)')
ax2.set_ylabel('SASA (Ų)')

ax3 = plt.subplot(133)
sns.violinplot(data=df, x='threshold', y='sasa_pMHC', ax=ax3)
ax3.set_title('SASA: Peptide-MHC Complex')
ax3.set_ylabel('SASA (Ų)')

plt.tight_layout()
plt.show()


# In[ ]:


fig = plt.figure(figsize=(14, 4))

ax1 = plt.subplot(131)
sns.violinplot(data=df, x='threshold', y='sasa_A', ax=ax1)
ax1.set_title('SASA: TCR Alpha Chain (A)')
ax1.set_ylabel('SASA (Ų)')

ax2 = plt.subplot(132)
sns.violinplot(data=df, x='threshold', y='sasa_B', ax=ax2)
ax2.set_title('SASA: TCR Beta Chain (B)')
ax2.set_ylabel('SASA (Ų)')

ax3 = plt.subplot(133)
sns.violinplot(data=df, x='threshold', y='sasa_TCR', ax=ax3)
ax3.set_title('SASA: TCR Complex (A+B)')
ax3.set_ylabel('SASA (Ų)')

plt.tight_layout()
plt.show()


# In[ ]:


fig = plt.figure(figsize=(14, 4))

ax1 = plt.subplot(131)
sns.violinplot(data=df, x='threshold2', y='sasa_difference', ax=ax1)
ax1.set_title('SASA Difference by Prediction Threshold (0.654)')
ax1.set_ylabel('|SASA_TCR - SASA_pMHC| (Ų)')

ax2 = plt.subplot(132)
sns.scatterplot(data=df, x='sasa_TCR', y='sasa_pMHC', alpha=0.5, ax=ax2)
ax2.set_xlabel('TCR SASA (Ų)')
ax2.set_ylabel('pMHC SASA (Ų)')
ax2.set_title('TCR vs pMHC SASA Scatter')

ax3 = plt.subplot(133)
sns.scatterplot(data=df, x='prediction', y='sasa_difference', alpha=0.5, ax=ax3)
ax3.set_xlabel('Prediction Score')
ax3.set_ylabel('|SASA_TCR - SASA_pMHC| (Ų)')
ax3.set_title('SASA Difference vs Prediction')

plt.tight_layout()
plt.show()


# In[27]:


df[['sasa_TCR', 'sasa_pMHC', 'sasa_difference']].describe()


# In[ ]:


from scipy.stats import mannwhitneyu

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Box plots
axes[0].boxplot([df['sasa_TCR'], df['sasa_pMHC']], labels=['TCR', 'pMHC'])
axes[0].set_ylabel('SASA (Å²)')
axes[0].set_title('Box Plot: TCR SASA vs pMHC SASA')
axes[0].grid(True, alpha=0.3)

# Violin plots
parts = axes[1].violinplot(
    [df['sasa_TCR'].dropna(), df['sasa_pMHC'].dropna()],
    positions=[1, 2], showmeans=True, showmedians=True,
)
axes[1].set_xticks([1, 2])
axes[1].set_xticklabels(['TCR', 'pMHC'])
axes[1].set_ylabel('SASA (Å²)')
axes[1].set_title('Violin Plot: TCR SASA vs pMHC SASA')
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.show()

u_stat, p_val = mannwhitneyu(df['sasa_TCR'], df['sasa_pMHC'], alternative="two-sided")
print(f"Mann-Whitney U statistic: {u_stat}")
print(f"P-value: {p_val}")
print(f"Mean TCR SASA: {df['sasa_TCR'].mean():.2f}")
print(f"Mean pMHC SASA: {df['sasa_pMHC'].mean():.2f}")
print(f"Mean Interface SASA (buried): {df['sasa_interface_tcr_pmhc'].mean():.2f}")


# In[ ]:


sns.violinplot(data=df, x='threshold', y='sasa_difference')
plt.title('SASA Difference between TCR and pMHC')
plt.ylabel('|SASA_TCR - SASA_pMHC| (Ų)')
plt.show()


# In[ ]:


from scipy.stats import mannwhitneyu

results = []

for col in [
    'sasa_M', 'sasa_P', 'sasa_A', 'sasa_B',
    'sasa_pMHC', 'sasa_TCR', 'sasa_difference', 'sasa_ratio',
    'sasa_pMHC_unbound', 'sasa_TCR_unbound',
    'sasa_buried_tcr_pmhc', 'sasa_interface_tcr_pmhc',
]:
    if col not in df.columns:
        continue

    group_false = df.loc[~df["threshold"], col].dropna()
    group_true = df.loc[df["threshold"], col].dropna()

    if len(group_false) == 0 or len(group_true) == 0:
        results.append({
            "metric": col, "n_false": len(group_false), "n_true": len(group_true),
            "u_statistic": np.nan, "p_value": np.nan,
            "median_false": np.nan, "median_true": np.nan,
        })
        continue

    u_stat, p_val = mannwhitneyu(group_false, group_true, alternative="two-sided")
    results.append({
        "metric": col,
        "n_false": len(group_false),
        "n_true": len(group_true),
        "u_statistic": u_stat,
        "p_value": p_val,
        "median_false": group_false.median(),
        "median_true": group_true.median(),
        "mean_false": group_false.mean(),
        "mean_true": group_true.mean(),
    })

mw_results = pd.DataFrame(results)
mw_results


# # SASA (Solvent Accessible Surface Area) Analysis
# 
# ## Overview
# This analysis compares the Solvent Accessible Surface Area (SASA) between:
# - **pMHC (Peptide-MHC)**: MHC chain (M) + Peptide chain (P)
# - **TCR**: TCR alpha chain (A) + TCR beta chain (B)
# 
# ## Key Metrics
# - `sasa_M`: SASA of MHC chain
# - `sasa_P`: SASA of Peptide chain
# - `sasa_A`: SASA of TCR alpha chain
# - `sasa_B`: SASA of TCR beta chain
# - `sasa_pMHC`: Total SASA of peptide-MHC complex
# - `sasa_TCR`: Total SASA of TCR complex
# - `sasa_difference`: Absolute difference between TCR and pMHC SASA
# - `sasa_ratio`: Ratio of TCR SASA to pMHC SASA
# 
# ## Methodology
# SASA is calculated using **Freesasa** with accurate atomic coordinate-based calculations.
# 
# ## Interpretation
# - Higher `sasa_difference` indicates greater surface area asymmetry between TCR and pMHC
# - `sasa_ratio` < 1 indicates pMHC has larger surface area than TCR
# - `sasa_ratio` > 1 indicates TCR has larger surface area than pMHC
# 
