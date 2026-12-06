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


def profile_peptide_interactions_from_single_chain_pdb(
    pdb_path: str,
    chain_seq: str,
    chain_ids: Optional[List[str]] = None,
    chain_labels: Optional[List[str]] = None,
    renumber: bool = True,
    save_to: Optional[str] = None,
    **kwargs,
) -> "pd.DataFrame":
    """
    Split a single-chain TCRdock PDB into MHC/peptide/TRA/TRB chains,
    load it with STCRpy, and run `tcr.profile_peptide_interactions()`.

    Parameters
    ----------
    pdb_path : str
        Path to the single-chain PDB.
    chain_seq : str
        '/'-separated sequences from `target_chainseq` in the order
        MHC / peptide / TRA / TRB.
    chain_ids : list of str, optional
        Output chain IDs. Default: ['M', 'P', 'A', 'B'].
    renumber, save_to, **kwargs
        Passed through to `tcr.profile_peptide_interactions()`.

    Returns
    -------
    pandas.DataFrame
        STCRpy peptide-interaction table.
    """
    import os
    import tempfile
    import stcrpy
    from Bio.PDB import PDBIO

    structure = split_to_pmhc_tcr_chains(pdb_path, chain_seq, chain_ids, chain_labels)

    with tempfile.NamedTemporaryFile(suffix=".pdb", delete=False) as fh:
        tmp_path = fh.name

    try:
        io = PDBIO()
        io.set_structure(structure)
        io.save(tmp_path)

        tcr = stcrpy.load_TCR(tmp_path)
        return tcr.profile_peptide_interactions(
            renumber=renumber,
            save_to=save_to,
            **kwargs,
        )
    finally:
        os.unlink(tmp_path)
