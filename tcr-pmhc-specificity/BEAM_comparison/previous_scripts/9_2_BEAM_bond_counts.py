#!/usr/bin/env python
# coding: utf-8
"""
Count peptide-centric interface bonds for every BEAM TCRdock structure.

Same bond definition as 9_0_contacts_analysis.ipynb (stcrpy
`profile_peptide_interactions`), so the resulting n_bonds_* / n_<subtype>_*
columns are directly comparable to the SARS-CoV-2 analysis.

Structures come from the TCRdock rerun
    tcrdock/dt_out/combined_BEAM_with_inSilicoNegatives_11Feb2026/row_*/
(the original alphafold_BEAM_run*_Feb2025 PDBs no longer exist - only .tsv/.npy).

Each row_*/target.tsv carries `file_name`, which joins to the BEAM analysis tables.

Writes dt/BEAM_bond_counts.csv incrementally, and is restartable: rows already
present in the output file are skipped, so re-running resumes where it stopped.
"""

import os
import sys
import time
import tempfile
from pathlib import Path
from typing import List, Optional
from multiprocessing import Pool

import pandas as pd

STRUCT_DIR = Path(
    "/rfs/project/rfs-iCNyzSAaucw/yzy21/yy/structure/tcrdock/dt_out/"
    "combined_BEAM_with_inSilicoNegatives_11Feb2026"
)
OUT = Path("dt/BEAM_bond_counts.csv").resolve()
N_WORKERS = int(os.environ.get("BOND_WORKERS", "20"))
LIMIT = int(os.environ.get("BOND_LIMIT", "0"))      # >0 = process only this many (testing)
OUT_OVERRIDE = os.environ.get("BOND_OUT", "")
MANIFEST = os.environ.get("BOND_MANIFEST", "")   # CSV with id,pdb,chainseq -> use instead of STRUCT_DIR
FLUSH_EVERY = 200

BOND_SUBTYPES = ["saltbridge", "hbond", "hydrophobic"]
CHAINS = ["M", "A", "B"]          # MHC, TCR alpha, TCR beta (P = peptide is the ligand)
BOND_COLS = [f"n_bonds_{c}" for c in CHAINS]
SUBTYPE_COLS = [f"n_{st}_{ch}" for st in BOND_SUBTYPES for ch in CHAINS]
ALL_COLS = BOND_COLS + SUBTYPE_COLS


# --- chain splitting, copied from 9_0_contacts_analysis.ipynb -----------------
def split_to_pmhc_tcr_chains(
    pdb_path: str,
    chain_seq: str,
    chain_ids: Optional[List[str]] = None,
    chain_labels: Optional[List[str]] = None,
):
    """Split a single-chain TCRdock PDB into MHC/peptide/TRA/TRB chains."""
    from Bio.PDB import PDBParser
    from Bio.PDB import Chain as PDBChain

    sequences = chain_seq.split("/")
    lengths = [len(s) for s in sequences]
    n = len(lengths)

    if chain_ids is None:
        chain_ids = ["M", "P", "A", "B"][:n] if n <= 4 else [str(i) for i in range(n)]
    if chain_labels is None:
        chain_labels = ["MHC", "peptide", "TRA", "TRB"][:n] if n <= 4 else [f"chain{i}" for i in range(n)]
    if len(chain_ids) != n:
        raise ValueError(f"chain_ids length {len(chain_ids)} != chain segments {n}")

    structure = PDBParser(QUIET=True).get_structure("input", pdb_path)
    model = structure[0]
    all_residues = list(model.get_residues())
    total = sum(lengths)
    if len(all_residues) != total:
        raise ValueError(
            f"PDB has {len(all_residues)} residues but chain_seq encodes {total} "
            f"(per-chain: {dict(zip(chain_labels, lengths))})."
        )

    for old_chain in list(model.get_chains()):
        model.detach_child(old_chain.id)

    offset = 0
    for cid, length in zip(chain_ids, lengths):
        new_chain = PDBChain.Chain(cid)
        model.add(new_chain)
        for residue in all_residues[offset: offset + length]:
            new_chain.add(residue)
        offset += length
    return structure


def profile_peptide_interactions_from_single_chain_pdb(
    pdb_path: str, chain_seq: str, renumber: bool = False, **kwargs
):
    # renumber=False on purpose. With renumber=True, stcrpy's _renumber_interactions
    # maps every contacting residue through the TCR variable-domain numbering and
    # raises KeyError for residues outside it (MHC positions, residue 0) - that
    # failed on ~30% of these structures. We only need per-chain / per-type counts,
    # which are unaffected by numbering.
    """Split the PDB, load with STCRpy, run profile_peptide_interactions()."""
    import stcrpy
    from Bio.PDB import PDBIO

    structure = split_to_pmhc_tcr_chains(pdb_path, chain_seq)
    with tempfile.NamedTemporaryFile(suffix=".pdb", delete=False) as fh:
        tmp_path = fh.name
    try:
        io = PDBIO()
        io.set_structure(structure)
        io.save(tmp_path)
        tcr = stcrpy.load_TCR(tmp_path)
        return tcr.profile_peptide_interactions(renumber=renumber, **kwargs)
    finally:
        os.unlink(tmp_path)


# --- per-structure worker -----------------------------------------------------
def _worker_init():
    """
    Give every worker its own scratch cwd.

    stcrpy/PLIP writes intermediate files using RELATIVE paths (./peptide.pdb and
    friends). With several workers sharing one cwd they overwrite each other and
    nearly every structure dies with "OSError: Bad input file ./peptide.pdb".
    Each worker therefore runs inside a private temp directory.
    """
    d = tempfile.mkdtemp(prefix=f"bondwork_{os.getpid()}_")
    os.chdir(d)


def count_bonds(task):
    row_dir, file_name, pdb, chainseq = task
    rec = {"row_dir": row_dir, "file_name": file_name}
    rec.update({c: 0 for c in ALL_COLS})
    rec["error"] = ""
    try:
        idf = profile_peptide_interactions_from_single_chain_pdb(
            pdb_path=str(pdb), chain_seq=str(chainseq)
        )
        if not idf.empty and "protein_chain" in idf.columns:
            counts = idf["protein_chain"].value_counts(dropna=True)
            for ch in CHAINS:
                rec[f"n_bonds_{ch}"] = int(counts.get(ch, 0))

            type_col = next(
                (c for c in ["type", "interaction_type", "bond_type"] if c in idf.columns),
                None,
            )
            if type_col is not None:
                lowered = idf[type_col].astype(str).str.lower()
                for st in BOND_SUBTYPES:
                    sub = idf.loc[lowered == st, "protein_chain"].value_counts(dropna=True)
                    for ch in CHAINS:
                        rec[f"n_{st}_{ch}"] = int(sub.get(ch, 0))
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
    return rec


def build_tasks():
    """One task per structure.

    With BOND_MANIFEST set, read (id, pdb, chainseq) straight from that CSV -
    used for the tcrvdb/immrep25 set, whose PDB paths live in collated_results.tsv
    rather than in row_*/ directories.
    """
    if MANIFEST:
        man = pd.read_csv(MANIFEST)
        return [(str(r.id), str(r.id), str(r.pdb), str(r.chainseq))
                for r in man.itertuples() if isinstance(r.pdb, str) and os.path.exists(r.pdb)]
    tasks = []
    for target in sorted(STRUCT_DIR.glob("row_*/target.tsv")):
        try:
            meta = pd.read_csv(target, sep="\t", nrows=1)
        except Exception:
            continue
        if "target_chainseq" not in meta.columns:
            continue
        pdbs = list(target.parent.glob("pred_row_*_model_1_model_2_ptm_ft4.pdb"))
        if not pdbs:
            continue
        tasks.append((
            target.parent.name,
            meta["file_name"].iloc[0] if "file_name" in meta.columns else None,
            str(pdbs[0]),
            meta["target_chainseq"].iloc[0],
        ))
    return tasks


def main():
    global OUT
    if OUT_OVERRIDE:
        OUT = Path(OUT_OVERRIDE).resolve()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tasks = build_tasks()
    print(f"structures found: {len(tasks)}", flush=True)

    done = set()
    if OUT.exists():
        prev = pd.read_csv(OUT)
        good = prev["error"].isna() | (prev["error"].astype(str).str.strip() == "")
        done = set(prev.loc[good, "row_dir"])
        if (~good).any():
            # drop previously-failed rows so they are retried and not duplicated
            prev.loc[good].to_csv(OUT, index=False)
            print(f"dropped {int((~good).sum())} previously-failed rows for retry", flush=True)
        print(f"resuming: {len(done)} already ok", flush=True)
    tasks = [t for t in tasks if t[0] not in done]
    if LIMIT:
        tasks = tasks[:LIMIT]
    print(f"to process: {len(tasks)} with {N_WORKERS} workers", flush=True)
    if not tasks:
        print("nothing to do")
        return

    t0 = time.time()
    buf, n = [], 0
    with Pool(N_WORKERS, initializer=_worker_init) as pool:
        for rec in pool.imap_unordered(count_bonds, tasks, chunksize=4):
            buf.append(rec)
            n += 1
            if len(buf) >= FLUSH_EVERY:
                pd.DataFrame(buf).to_csv(
                    OUT, mode="a" if OUT.exists() else "w",
                    header=not OUT.exists(), index=False,
                )
                buf = []
                rate = n / (time.time() - t0)
                print(f"  {n}/{len(tasks)}  {rate:.1f}/s  "
                      f"eta {(len(tasks)-n)/max(rate,1e-9)/60:.0f} min", flush=True)
    if buf:
        pd.DataFrame(buf).to_csv(
            OUT, mode="a" if OUT.exists() else "w",
            header=not OUT.exists(), index=False,
        )

    res = pd.read_csv(OUT)
    ok = res["error"].isna() | (res["error"].astype(str) == "")
    print(f"\ndone in {(time.time()-t0)/60:.1f} min -> {OUT}")
    print(f"  rows: {len(res)} | ok: {int(ok.sum())} | failed: {int((~ok).sum())}")
    if (~ok).any():
        print("  first errors:", res.loc[~ok, "error"].head(3).tolist())
    print(res.loc[ok, BOND_COLS].describe().round(2).to_string())


if __name__ == "__main__":
    main()
