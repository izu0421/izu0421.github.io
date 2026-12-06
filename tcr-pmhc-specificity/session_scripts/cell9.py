from collections import Counter

bond_subtypes = ['saltbridge', 'hbond', 'hydrophobic']
chains = ['M', 'A', 'B']

bond_count_columns = ['n_bonds_M', 'n_bonds_A', 'n_bonds_B']
subtype_columns = [f'n_{st}_{ch}' for st in bond_subtypes for ch in chains]
all_new_columns = bond_count_columns + subtype_columns

df[all_new_columns] = 0

chain_counts = Counter()
failed_rows = []
processed_rows = 0

for idx, row in df.iterrows():
    pdb_path = row['model_pdbfile']
    chain_seq = row['target_chainseq']

    if pd.isna(pdb_path) or pd.isna(chain_seq):
        failed_rows.append((idx, 'missing model_pdbfile or target_chainseq'))
        continue

    try:
        interactions_df = profile_peptide_interactions_from_single_chain_pdb(
            pdb_path=str(pdb_path),
            chain_seq=str(chain_seq),
        )

        if not interactions_df.empty and 'protein_chain' in interactions_df.columns:
            counts = interactions_df['protein_chain'].value_counts(dropna=True)

            df.at[idx, 'n_bonds_M'] = int(counts.get('M', 0))
            df.at[idx, 'n_bonds_A'] = int(counts.get('A', 0))
            df.at[idx, 'n_bonds_B'] = int(counts.get('B', 0))

            for chain, n in counts.items():
                chain_counts[str(chain)] += int(n)

            # subtype counts
            type_col = next(
                (c for c in ['type', 'interaction_type', 'bond_type'] if c in interactions_df.columns),
                None,
            )
            if type_col is not None:
                for st in bond_subtypes:
                    mask = interactions_df[type_col].str.lower() == st
                    sub = interactions_df.loc[mask, 'protein_chain'].value_counts(dropna=True)
                    for ch in chains:
                        df.at[idx, f'n_{st}_{ch}'] = int(sub.get(ch, 0))

        processed_rows += 1

    except Exception as e:
        failed_rows.append((idx, str(e)))

chain_interaction_totals = df[bond_count_columns].sum().rename(
    {'n_bonds_M': 'M', 'n_bonds_A': 'A', 'n_bonds_B': 'B'}
).sort_values(ascending=False)

print('Processed rows:', processed_rows)
print('Failed rows:', len(failed_rows))
if failed_rows:
    print('First 10 failures:', failed_rows[:10])

df[all_new_columns].head()
