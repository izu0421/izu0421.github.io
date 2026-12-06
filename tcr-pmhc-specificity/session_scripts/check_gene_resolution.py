#!/usr/bin/env python
"""Check how many atlas TCR V/J gene names resolve against TCRdock's germline db."""
import csv
from pathlib import Path
import pandas as pd

TCRDOCK_DIR = Path("/rfs/project/rfs-iCNyzSAaucw/yzy21/micromamba/TCRdock")
PARQUET = Path("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/"
               "-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/"
               "0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad/atlas_clonotypes.parquet")


def load_valid_human_genes():
    v_genes, j_genes = set(), set()
    combo_path = TCRDOCK_DIR / "tcrdock" / "tcrdist" / "db" / "combo_xcr_w_mouse_and_human.tsv"
    with open(combo_path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            if row['organism'] == 'human' and row['chain'] in ('A', 'B') and row['region'] == 'J':
                j_genes.add(row['id'])
    valign_path = TCRDOCK_DIR / "tcrdock" / "db" / "new_human_vg_alignments_v1.tsv"
    with open(valign_path) as f:
        for row in csv.DictReader(f, delimiter='\t'):
            v_genes.add(row['v_gene'])
    return {'va': v_genes, 'vb': v_genes, 'ja': j_genes, 'jb': j_genes}


def resolve_gene_allele(gene, valid_genes):
    if gene in valid_genes:
        return gene, False
    base = gene.split('*')[0]
    fallback = f"{base}*01"
    if fallback in valid_genes:
        return fallback, True
    return None, None


valid = load_valid_human_genes()
print(f"db V genes (new_human_vg_alignments_v1.tsv): {len(valid['va'])}")
print(f"db J genes (combo human A/B region J):       {len(valid['ja'])}")
print("db V genes with DV, sample:",
      sorted(g for g in valid['va'] if 'DV' in g)[:8])
print()

df = pd.read_parquet(PARQUET)
print(f"parquet rows: {len(df)}  columns: {list(df.columns)}")
COLMAP = {'vj_v': 'va', 'vj_j': 'ja', 'vdj_v': 'vb', 'vdj_j': 'jb'}
df = df.rename(columns=COLMAP)
print(df[['va', 'ja', 'vb', 'jb']].head(3).to_string())
print()

# ---- Q5: DV convention in the ATLAS ----
print("=== DV convention check (atlas, raw) ===")
for col in ['va', 'vb']:
    u = df[col].astype(str).unique()
    slash = sorted(g for g in u if '/DV' in g)
    under = sorted(g for g in u if '_DV' in g)
    print(f"{col}: {len(slash)} names with '/DV', {len(under)} names with '_DV'")
    if slash:
        print(f"   slash examples: {slash[:6]}")
    if under:
        print(f"   underscore examples: {under[:6]}")
print()

# ---- Q4: distinct-name resolution, per column ----
results = {}
unresolvable_all = {}
for col in ['va', 'ja', 'vb', 'jb']:
    vg = valid[col]
    names = sorted(set(df[col].astype(str)))
    exact = fb = bad = 0
    bad_names = []
    mapping = {}
    for n in names:
        g, used_fb = resolve_gene_allele(n, vg)
        mapping[n] = g
        if g is None:
            bad += 1
            bad_names.append(n)
        elif used_fb:
            fb += 1
        else:
            exact += 1
    results[col] = dict(n_distinct=len(names), exact=exact, fallback=fb,
                        unresolvable=bad, bad_names=bad_names, mapping=mapping)
    unresolvable_all[col] = bad_names
    print(f"=== {col} ===  distinct={len(names)}  exact={exact}  "
          f"*01-fallback={fb}  unresolvable={bad}")
    if bad_names:
        print(f"   unresolvable ({len(bad_names)}): {bad_names}")
    print()

allbad = sorted(set(n for v in unresolvable_all.values() for n in v))
print(f"union of unresolvable names across all 4 cols ({len(allbad)}): {allbad}")
print()

# ---- clonotype-level pass fraction ----
ok = pd.Series(True, index=df.index)
for col in ['va', 'ja', 'vb', 'jb']:
    m = results[col]['mapping']
    ok &= df[col].astype(str).map(lambda n: m[n] is not None)

n = len(df)
print(f"=== CLONOTYPE LEVEL (all {n} clonotypes) ===")
print(f"all four genes resolvable: {ok.sum()}  ({ok.mean()*100:.4f}%)")
print(f"failing: {(~ok).sum()}")
# which column drives failures
for col in ['va', 'ja', 'vb', 'jb']:
    m = results[col]['mapping']
    bad_col = df[col].astype(str).map(lambda x: m[x] is None)
    print(f"   {col} unresolvable in {bad_col.sum()} clonotypes")
print()

cov = df['pathogen'].astype(str) == 'SARS-CoV-2'
print(f"=== SARS-CoV-2 subset ({cov.sum()} clonotypes) ===")
okc = ok[cov]
print(f"all four genes resolvable: {okc.sum()}  ({okc.mean()*100:.4f}%)")
print(f"failing: {(~okc).sum()}")
for col in ['va', 'ja', 'vb', 'jb']:
    m = results[col]['mapping']
    bad_col = df.loc[cov, col].astype(str).map(lambda x: m[x] is None)
    print(f"   {col} unresolvable in {bad_col.sum()} SARS-CoV-2 clonotypes")
print()

# fallback usage at clonotype level
for col in ['va', 'ja', 'vb', 'jb']:
    vg = valid[col]
    fbmap = {n: (resolve_gene_allele(n, vg)[1] is True) for n in set(df[col].astype(str))}
    cnt = df[col].astype(str).map(fbmap).sum()
    print(f"{col}: {cnt} clonotypes use the *01 fallback ({cnt/n*100:.2f}%)")
