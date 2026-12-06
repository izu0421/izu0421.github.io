from typing import List, Dict, Optional
from Bio.PDB import PDBParser, NeighborSearch


def interchain_contacts_from_pdb(
    pdb_path: str,
    nonpolar_threshold: float = 4.5,
    polar_threshold: float = 3.35,
    include_hetatm: bool = False,
):
    """
    Parse a PDB file with Biopython and return inter-chain atom-atom contacts.

    Contact rules:
    - nonpolar contact: both atoms are carbon (C), distance <= nonpolar_threshold
    - polar contact: both atoms are in {N, O, S, P}, distance <= polar_threshold

    Chain pair ordering is canonicalized (chain_i <= chain_j alphabetically).

    Returns
    -------
    pandas.DataFrame
        Columns:
        [chain_i, resname_i, resid_i, atom_i,
         chain_j, resname_j, resid_j, atom_j,
         distance, contact_type]
    """
    import pandas as pd

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("input", pdb_path)

    nonpolar_elements = {"C"}
    polar_elements = {"N", "O", "S", "P"}

    def _element(atom) -> str:
        el = (atom.element or "").strip().upper()
        if el:
            return el
        guessed = "".join(ch for ch in atom.get_name() if ch.isalpha()).upper()
        return guessed[0] if guessed else ""

    def _resid_str(residue) -> str:
        _, resseq, icode = residue.id
        icode = (icode or "").strip()
        return f"{resseq}{icode}"

    atoms = []
    for atom in structure.get_atoms():
        residue = atom.get_parent()
        hetflag = residue.id[0]
        if not include_hetatm and hetflag != " ":
            continue

        element = _element(atom)
        if element == "H":
            continue

        altloc = atom.get_altloc()
        if altloc not in (" ", "A"):
            continue

        atoms.append(atom)

    ns = NeighborSearch(atoms)
    atom_pairs = ns.search_all(nonpolar_threshold)

    contacts: List[Dict] = []
    for a1, a2 in atom_pairs:
        res1 = a1.get_parent()
        res2 = a2.get_parent()
        ch1 = res1.get_parent()
        ch2 = res2.get_parent()

        # Inter-chain only
        if ch1.id == ch2.id:
            continue

        # Canonicalize order so chain_i <= chain_j
        if ch1.id > ch2.id:
            a1, a2 = a2, a1
            res1, res2 = res2, res1
            ch1, ch2 = ch2, ch1

        elem_i = _element(a1)
        elem_j = _element(a2)
        dist = float(a1 - a2)

        contact_type: Optional[str] = None
        if elem_i in nonpolar_elements and elem_j in nonpolar_elements:
            if dist <= nonpolar_threshold:
                contact_type = "nonpolar"
        elif elem_i in polar_elements and elem_j in polar_elements:
            if dist <= polar_threshold:
                contact_type = "polar"

        if contact_type is None:
            continue

        contacts.append(
            {
                "chain_i": ch1.id or "_",
                "resname_i": res1.get_resname(),
                "resid_i": _resid_str(res1),
                "atom_i": a1.get_name(),
                "chain_j": ch2.id or "_",
                "resname_j": res2.get_resname(),
                "resid_j": _resid_str(res2),
                "atom_j": a2.get_name(),
                "distance": dist,
                "contact_type": contact_type,
            }
        )

    out = pd.DataFrame(
        contacts,
        columns=[
            "chain_i",
            "resname_i",
            "resid_i",
            "atom_i",
            "chain_j",
            "resname_j",
            "resid_j",
            "atom_j",
            "distance",
            "contact_type",
        ],
    )

    if not out.empty:
        out = out.sort_values("distance", ascending=True).reset_index(drop=True)

    return out


def residue_contacts_by_chain_pair(atom_contacts: "pd.DataFrame") -> "pd.DataFrame":
    """
    Collapse atom-level contacts to residue-level, grouped by chain pair.

    Returns
    -------
    pandas.DataFrame sorted by chain_pair then min_distance.
        Columns: chain_pair, chain_i, resname_i, resid_i,
                 chain_j, resname_j, resid_j,
                 n_contacts, n_polar, n_nonpolar, min_distance, contact_types
    """
    import pandas as pd

    if atom_contacts.empty:
        return pd.DataFrame(
            columns=[
                "chain_pair", "chain_i", "resname_i", "resid_i",
                "chain_j", "resname_j", "resid_j",
                "n_contacts", "n_polar", "n_nonpolar", "min_distance", "contact_types",
            ]
        )

    grp = (
        atom_contacts.groupby(
            ["chain_i", "resname_i", "resid_i", "chain_j", "resname_j", "resid_j"],
            sort=False,
        )
        .agg(
            n_contacts=("distance", "count"),
            n_polar=("contact_type", lambda x: (x == "polar").sum()),
            n_nonpolar=("contact_type", lambda x: (x == "nonpolar").sum()),
            min_distance=("distance", "min"),
            contact_types=("contact_type", lambda x: ",".join(sorted(set(x)))),
        )
        .reset_index()
    )

    grp.insert(0, "chain_pair", grp["chain_i"] + "-" + grp["chain_j"])
    grp = grp.sort_values(["chain_pair", "min_distance"]).reset_index(drop=True)
    return grp


def chain_pair_summary(atom_contacts: "pd.DataFrame") -> "pd.DataFrame":
    """
    Top-level summary: one row per chain pair.

    Returns
    -------
    pandas.DataFrame sorted by chain_pair.
        Columns: chain_pair, chain_i, chain_j,
                 n_atom_contacts, n_polar, n_nonpolar,
                 n_residue_pairs, min_distance
    """
    import pandas as pd

    if atom_contacts.empty:
        return pd.DataFrame(
            columns=[
                "chain_pair", "chain_i", "chain_j",
                "n_atom_contacts", "n_polar", "n_nonpolar",
                "n_residue_pairs", "min_distance",
            ]
        )

    tmp = atom_contacts.copy()
    tmp["chain_pair"] = tmp["chain_i"] + "-" + tmp["chain_j"]
    tmp["res_pair"] = tmp["chain_i"] + "_" + tmp["resid_i"] + ":" + tmp["chain_j"] + "_" + tmp["resid_j"]

    grp = (
        tmp.groupby(["chain_pair", "chain_i", "chain_j"], sort=False)
        .agg(
            n_atom_contacts=("distance", "count"),
            n_polar=("contact_type", lambda x: (x == "polar").sum()),
            n_nonpolar=("contact_type", lambda x: (x == "nonpolar").sum()),
            n_residue_pairs=("res_pair", "nunique"),
            min_distance=("distance", "min"),
        )
        .reset_index()
        .sort_values("chain_pair")
        .reset_index(drop=True)
    )
    return grp


# Example:
# atom_df = interchain_contacts_from_pdb("your_structure.pdb")
# res_df  = residue_contacts_by_chain_pair(atom_df)
# summary = chain_pair_summary(atom_df)
# summary