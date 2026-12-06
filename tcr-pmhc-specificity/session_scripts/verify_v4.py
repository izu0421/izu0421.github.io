from pathlib import Path
import pandas as pd
SP = Path("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
CLON=['vj_aa','vj_v','vj_j','vdj_aa','vdj_v','vdj_j']
c=pd.read_parquet(SP/"atlas_cells.parquet", columns=CLON+['pathogen'])
for col in CLON+['pathogen']: c[col]=c[col].astype(str)
print("cell rows:", len(c))
print("cells with any 'nan' in clonotype cols:", int((c[CLON]=='nan').any(axis=1).sum()))
full = c[~(c[CLON]=='nan').any(axis=1)]
print("cells with all 6 present:", len(full))
print("unique clonotypes (6-tuple):", len(full.drop_duplicates(CLON)))
cov = full[full['pathogen']=='SARS-CoV-2']
print("SARS-CoV-2 cells (full chains):", len(cov))
print("unique SARS-CoV-2 clonotypes (from CELLS):", len(cov.drop_duplicates(CLON)))
print("unique 7-tuple incl pathogen (all):", len(full.drop_duplicates(CLON+['pathogen'])))
# how many clonotypes have >1 distinct pathogen label
g = full.drop_duplicates(CLON+['pathogen']).groupby(CLON, observed=True).size()
print("clonotypes with >1 pathogen label:", int((g>1).sum()))
# parquet clonotype table label
d=pd.read_parquet(SP/"atlas_clonotypes.parquet")
print("clonotype-table rows labelled SARS-CoV-2:", int((d['pathogen']=='SARS-CoV-2').sum()))
covset = set(map(tuple, cov.drop_duplicates(CLON)[CLON].values))
dtup = set(map(tuple, d.loc[d['pathogen']=='SARS-CoV-2', CLON].values))
print("true covid clonotypes NOT labelled covid in clonotype table:", len(covset-dtup))
print("pathogen value counts (cells, full):")
print(full['pathogen'].value_counts().head(12))
