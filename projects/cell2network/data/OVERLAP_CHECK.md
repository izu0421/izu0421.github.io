# Overlap check — candidate datasets vs spec atlases B & C

Before downloading any supplementary atlas, each candidate was cross-referenced
against the datasets already inside atlas B and atlas C, because re-downloading a
dataset that a meta-analysis already ingested would **double-count patients and
break the cross-atlas replication filter** (Stage 1).

## How overlap was determined

Two different levels of rigor for the two atlases — stated honestly because it
matters for how much to trust each side of the check:

- **Atlas C** (*Circulating CD4 landscape*, Cell Genomics 2024) — **definitive,
  tool-verified.** This meta-analysis's GitHub repo
  (`yyoshiaki/autoimmune10x_CD4T_Manuscript_2023`) has **one
  `meta_analysis/<accession>/` folder per reused dataset**, fetched via the
  GitHub API this session. The accession list below is read directly off those
  folder names — no inference.
- **Atlas B** (*Interpretable inflammation landscape*, Nat Med 2025) — **partial.**
  Its own in-house data is the GEO **GSE248688 SuperSeries** (+ EGA-controlled
  SCGT00/05), confirmed from the paper's data-availability text. Its *reused*
  public datasets are listed in the repo file
  `01_data_processing/datasets/INFLAMMATION_ATLAS_datasets_curated.csv` (fetched
  this session; 25 rows, 8 in-house + 17 public) — **but that CSV labels the
  reused sets only by author-year (e.g. `Reyes2020`, `Perez2022`); it contains
  no GEO accessions** (verified: zero accession tokens in the file). So the
  atlas-B overlap check is a **study-identity match by author-year**, not by
  accession.

**Why the verdicts are still safe:** none of the 6 clean candidates correspond
to any author-year study in atlas B's list (they are recent RA/UC/T1D/psoriasis
studies, distinct from atlas B's reused publications), and the two DROPs are
driven entirely by the definitive atlas-C folder match. No verdict depends on
guessing an atlas-B accession.

## Result

| candidate | disease | in atlas B | in atlas C | decision |
|-----------|---------|:----------:|:----------:|----------|
| GSE125527 | UC (colon+blood) | – | – | **DOWNLOAD** |
| GSE261334 | UC (circulating) | – | – | **DOWNLOAD** |
| GSE245403 | RA (sorted blood) | – | – | **DOWNLOAD** |
| GSE255108 | RA (arthritis) | – | – | **DOWNLOAD** (DEGs only at series level) |
| GSE243270 | T1D (blood) | – | – | **DOWNLOAD** |
| GSE150672 | psoriasis (skin) | – | – | **DOWNLOAD** (skin, comparator only) |
| GSE144744 | MS (PBMC) | – | ✓ | **DROP — already in atlas C** |
| GSE195452 | SSc (skin) | – | ✓ | **DROP — already in atlas C** |

## Atlas C reused GEO accessions (avoid all of these)
GSE132338, GSE133028, GSE135779, GSE138266, GSE144744, GSE149689, GSE150728,
GSE157278, GSE158055, GSE163314, GSE168732, GSE174188, GSE181279, GSE185857,
GSE194315, GSE195452 — plus E-MTAB-10026, HRA000155, PRJNA605083, and two
JGA/CNCB-hosted sets (folders `3993994`, `577860`, `CeD`, `1M_PBMC_T1D_Parse`).

## Atlas B reused studies (author-year labels — exactly as in its curated CSV)
These are the 17 `dataSource=public` rows in
`INFLAMMATION_ATLAS_datasets_curated.csv`, verbatim (the CSV carries **no** GEO
accessions, so they are given as study labels, not accessions):

Reyes2020 (sepsis), Cillo2020 (HNSCC), Zhang2023 (HBV), Schafflick2020 (MS),
Liu2021 (NPC), Palshikar2022 (HIV), Terekhova2023 (HC aging), Perez2022 (SLE),
Ramachandran2019 (cirrhosis), Martin2019 (IBD-CD), Wang2020 (HIV),
Savage2021 (SLE), Jiang2020 (sepsis), Mistry2019 (SLE), COMBAT2022
(COVID/Flu/sepsis), Ren2021 (COVID), 10XGenomics (PBMC HC).

To map any of these to a GEO accession before reusing it elsewhere, look up the
source publication — do **not** trust a remembered accession. None of the 6
clean candidates match any of these studies.

## Note on GSE144744 (MS)
It looked attractive as a candidate (has its own internal validation cohort),
but atlas C already ingested it — so it cannot serve as an *independent*
replication cohort here. Dropped.

## Atlas D — pan-autoimmune immune atlas (Qu lab, iScience 2026)
DOI 10.1016/j.isci.2025.114515 (PMID 41561386), code
`github.com/QuKunLab/pan-autoimmune_disease`. 1,332,505 cells / 239 samples
across six autoimmune diseases (SLE, RA, IBD, MS, SSc, pSS), blood + tissue.
Like atlases B and C, it is a **meta-analysis of public data**, so we treat it
as a **reference/benchmark, not a data source** — but its component accessions
must go on the avoid-list.

Reused public GEO accessions (from its data-availability + key-resources table):
GSE125527, GSE128169, GSE137029, GSE138266, GSE144744, GSE157278, GSE162183,
GSE173706, GSE183047, GSE198805, GSE221648, GSE228421, GSE230842, GSE248121,
GSE278330 — plus E-MTAB-8142, SDY997, HRA000155, HRA003613. Its own NEW data is
GSA-human **HRA011522** (controlled access, DAC-gated).

**⚠️ Collision:** atlas D reuses **GSE125527**, which is one of our 6 downloaded
datasets. We use GSE125527 directly (as a primary UC source), NOT via atlas D, so
there is no double-count *today* — but **do not also ingest atlas D's cells**, or
GSE125527 would be counted twice. GSE138266 / GSE144744 / GSE157278 are also in
atlas C (already on the avoid-list).

Value of atlas D to this project (use, don't ingest):
- **GC08 → TNFSF13B (BAFF) → plasma-cell activation** in CD14+ monocytes — a known,
  directional, druggable axis (belimumab); a positive control for Stage 3 cascade
  reconstruction.
- Its RF **disease-differentiating gene signatures** — an external reference to
  sanity-check our replication-filtered RA/UC directions (Stage 1).

### Component-level dedup (what we can safely pull from atlas D)
The "don't ingest" rule is about atlas D's *integrated object* (re-using it would
double-count shared cells). Individual NON-duplicate raw component datasets are
fine to download directly. Atlas D lists 21 components; classification:

| # | Class | Accessions |
|---|-------|-----------|
| 5 | DROP — duplicate | GSE125527 (our UC download); GSE138266, GSE144744 (MS), GSE157278 (pSS), HRA000155 (RA) — all in atlas C |
| 4 | Access-gated | SCP259 (SingleCellPortal), SDY997 (ImmPort), HRA003613, HRA011522 (GSA-controlled; HRA011522 = atlas D's own new data) |
| 12 | NEW, freely downloadable | GSE137029 (SLE, blood); GSE128169 (SSc, tissue); GSE162183/173706/183047/198805/221648/228421/230842/248121/278330 + E-MTAB-8142 (all psoriasis, skin) |

Note: psoriasis was atlas D's **external held-out validation** disease, not part of
its core 6-disease atlas — hence 10 psoriasis skin datasets but they are skin, not
circulating immune cells. Of the 12 NEW downloadable sets, only **GSE137029 is
blood/PBMC** (on-target for a circulating-CD4 design).

**Downloaded (script 09):** GSE137029 only — Perez et al. (PMID 33127880),
multiplexed droplet scRNA-seq, ~1M PBMC immune cells, SLE + HC. Two MatrixMarket
triplets (`sle` ~250k cells, `flare` ~50k cells), 2.9 GB, at
`data/extra_atlases/GSE137029/`. Adds **SLE** to blood disease coverage.

## Patient atlases B & C + whole-transcriptome (>16k gene) filter

User constraint: **single-cell, whole-transcriptome only (>16,000 genes).**
Applied to the deposited matrices we hold:

| Dataset | Disease | Genes in matrix | >16k? |
|---------|---------|-----------------|-------|
| GSE243270 | T1D | 58,303 | keep |
| GSE150672 | psoriasis (skin) | 39,647 | keep |
| GSE261334 | UC | 33,538 | keep |
| GSE137029 | SLE | 18,190 | keep |
| GSE125527 | UC | 10,160 | **DROP** (pre-filtered matrix) |
| GSE245403 | RA | 378 | **DROP** (targeted panel) |

Consequence: the filter removes GSE125527 (half the UC replication pair) and
GSE245403 (our only RA blood set). This is why the large whole-transcriptome
patient atlases are needed as the primary disease-direction source.

**Atlas B = "nat med" (Inflammation PBMC landscape, Nat Med 2025,
10.1038/s41591-025-04126-3).** Processed whole-transcriptome AnnData on OPEN
Zenodo (versioned record **14851902**, concept 14851901):
- `INFLAMMATION_ATLAS_main_afterQC.h5ad` (~17.2 GB) — main atlas
- `INFLAMMATION_ATLAS_validation_afterQC.h5ad` (~2.5 GB)
- `INFLAMMATION_ATLAS_external_afterQC.h5ad` (~2.1 GB)
- `INFLAMMATION_ATLAS_afterQC_sampleMetadata.csv`, `scANVI_models.zip`
Download URL pattern: `https://zenodo.org/api/records/14851902/files/<key>/content`.
DOWNLOADED (script 10): main + validation + metadata to
`data/atlases/atlasB_natmed/`. Sample metadata has disease / diseaseStatus /
patientID / timepoint / treatmentStatus / therapyResponse — full Stage-1 structure.

**Atlas C = "yazumizu" (Yasumizu et al., circulating CD4 landscape, Cell Genom
2024, 10.1016/j.xgen.2023.100473).** NO anonymous bulk-download route:
- Single-cell data: SingleCellPortal **SCP1963** — requires an authenticated
  account + bulk-download token (page 302-redirects to auth).
- Raw sequencing: JGA **JGAS000482 / JGAS000578** — controlled access (application).
- GitHub `yyoshiaki/autoimmune10x_CD4T_Manuscript_2023` and its Zenodo records are
  CODE only. figshare 10.6084/m9.figshare.23983038 has meta-analysis summary stats.
Status: PENDING — needs SCP login/token or a JGA data-access application. Not a wget.

**"Hu" dataset:** named by user but NOT in the project spec; identity unconfirmed
(user cancelled the clarification). Held until identified — not downloaded.

### Combined circulating-immune disease coverage (after this download)
| Disease | Blood datasets | Notes |
|---------|----------------|-------|
| UC  | GSE125527, GSE261334 | replication pair (Stage 1) |
| RA  | GSE245403 (+ GSE255108 DEG-only) | targeted panel |
| SLE | GSE137029 | NEW from atlas D |
| T1D | GSE243270 | |
| psoriasis | GSE150672 (skin) | skin only |
| SSc | (GSE128169 tissue — not downloaded) | tissue only |
