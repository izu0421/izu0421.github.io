# cell2network

**Reversing pathogenic CD4 T cell states to nominate repurposable drugs.**
Gladstone × Claude Science hackathon — autoimmune / inflammation track.

The pipeline, in one breath: define a replication-filtered pathogenic CD4
direction per disease (Stages 1–2, patient atlases B+C) → score which of
the ~18k CRISPRi knockdowns anti-correlate with that direction per activation
context → hand each top target + its KD DEGs to the `cell2network` agent, which
reconstructs the signed signalling cascade and exposes druggable intermediate
nodes (Stage 3) → map those nodes to repurposable drugs in ChEMBL (Stage 4) →
validate in silico via KD self-consistency (Stage 5) → propose the
wet-lab experiment (Stage 6).

> **Note:** Tahoe-100M validation is **disabled** for now (per team decision).
> Stage 5 uses the internal KD self-consistency readout only. The
> `tahoe_reversal_score` column is kept in the contract (nullable, always null)
> so the schema stays frozen if Tahoe is re-enabled later.

Everything is held together by the fixed parquet **data contracts** in
`results/` (see `results/README_contracts.md`) and one central
`id_map.tsv` (HGNC symbol ↔ Ensembl ↔ UniProt). Two people never touch the
same file; the contracts are the handshake.

## Layout

```
cell2network/
  data/                 # downloads (NOT committed) — see scripts/00_download.sh
  scripts/
    00_download.sh          # fetch id_map source (HGNC) + dataset download notes
    00_setup.py             # build id_map.tsv, freeze empty contracts, write mock inputs
    01_disease_signatures.py   # Stage 1  (Track Data)   -> results/disease_signatures.parquet
    02_reversal_scoring.py     # Stage 2  (Track Data)   -> results/reversal_ranking.parquet
    04_chembl.py               # Stage 4  (Track Tool)   -> results/drug_candidates.parquet
    05_validation.py           # Stage 5  (either)       -> results/validation_report.parquet
  cell2network/         # the importable tool (Stage 3)
    __init__.py  graph.py  agent.py  baseline.py  druggability.py
  results/              # the parquet contracts (frozen schema) + mock inputs
  notebooks/            # exploration + final figures
  PROPOSAL.md           # Stage 6 wet-lab write-up
  README.md
```

## Reproduce the hour-1 setup

Run on the GPU workstation inside the `pertpy` micromamba env:

```bash
cd /data/yzy21/yy/cs/cell2network
bash scripts/00_download.sh          # fetches data/hgnc_complete_set.txt
micromamba run -n pertpy python scripts/00_setup.py
```

This produces:
- `id_map.tsv`               — symbol ↔ Ensembl ↔ UniProt (from HGNC complete set)
- `results/*.parquet`        — the four frozen §6 contracts (empty, typed headers)
- `results/mock_reversal_ranking.parquet` + `results/mock_kd_degs.parquet`
  — 3 toy targets (PTPN2, PTPN22, IL2RA) so Track Tool (Stage 3) can start
  immediately, before Track Data delivers the real ranking.

## Focus diseases

**Not yet decided.** The spec *recommends* rheumatoid arthritis (**RA**) and
ulcerative colitis (**UC**) — both strongly represented in atlases B and C — but
the team has not committed. The mock inputs use RA/UC as placeholders only.
Freeze the choice together before Stage 1 (spec §8, "Shared, hour 1").

## Environment

All work runs on `teichlab-1` in the `pertpy` micromamba env
(`micromamba run -n pertpy ...`). Do not use the local sandbox env.

## Status: retired (last work 2026-07-14; archived 2026-12-04)

Hackathon project, not continued. Everything small is in this repo: code (`scripts/`, `cell2network/`),
all run logs (`logs_*.txt`), the parquet contracts in `results/`, the scANVI model (`scanvi_model/`), and
the small derived tables under `data/` (integrated CD4 summaries, per-cell disease enrichment, pseudobulks of
the extra atlases, the MS genetic-evidence table, the scANVI latent). The local `data/` folder (72 GB) was deleted.

`Perturb2Target/` was a separate clone of the collaborator repo
[odeb1/Perturb2Target](https://github.com/odeb1/Perturb2Target) at commit `634ec39`; re-clone it there.

### Not in git: how to get it back

| deleted | size | source |
| --- | --- | --- |
| `data/atlases/atlasB_natmed/INFLAMMATION_ATLAS_{main,validation}_afterQC.h5ad` | 17.2 + 2.5 GB | Zenodo [14851902](https://zenodo.org/records/14851902), `scripts/10_download_atlasB_natmed.sh` (md5 main `14fa25b5ff8d5703e13838b2f17274c5`, validation `32fe8866b1de6a2b08ce9740de31c9c2`) |
| `data/atlases/atlasC_yasumizu/SCP1963/` | 2.8 GB | Single Cell Portal SCP1963 (Yasumizu et al.) |
| `data/perturb_atlas/GWCD4i.DE_stats.h5ad` + `suppl_tables/` | 16.8 GB | genome-scale CD4 Perturb-seq (Marson lab 2025), `scripts/13_download_perturb_atlas.sh` |
| `data/extra_atlases/GSE*` | 3.6 GB | GEO, `scripts/06_download_extra_atlases.sh`, `scripts/09_download_qulab_sle.sh` |
| `data/hgnc_complete_set.txt` | 17 MB | HGNC, `scripts/00_download.sh` |
| `data/atlases/*/cd4/*.h5ad` | 9.8 GB | `scripts/11_extract_cd4_atlasB.py`, `scripts/12_extract_cd4_atlasC.py` |
| `data/integrated/cd4_BC_singlecell{,_v2}.h5ad`, `cd4_BC_{scvi,scanvi,integrated_10pct}.h5ad`, `cd4_BC_scvi_latent.npz` | 22.8 GB | `scripts/14_*` → `scripts/20_build_integrated_h5ad.py` |
| `data/extra_atlases/integrated/integrated_cd4_pseudobulk.h5ad` | 11.5 MB | `scripts/08_build_integrated_cd4.py` |
