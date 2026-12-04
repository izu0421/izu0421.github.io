# §6 Data contracts — FROZEN

These schemas are the handshake between tracks. Each stage reads/writes exactly
these columns and dtypes. **Do not add, rename, or retype columns** without
telling the whole team — every integration bug in a project like this is an
ID-mismatch or schema-drift bug. Gene IDs are **HGNC symbols everywhere**;
resolve to Ensembl/UniProt via the shared `id_map.tsv`.

The empty typed parquet files are created by `scripts/00_setup.py` so that any
stage can `pd.read_parquet(...)` and immediately see the expected columns and
dtypes even before real data lands.

---

## disease_signatures.parquet   (Stage 1 output, Track Data)

| column        | dtype              | meaning |
|---------------|--------------------|---------|
| `disease`     | string             | disease label, controlled vocab (e.g. `RA`, `UC`) |
| `gene`        | string (HGNC)      | gene symbol |
| `logFC`       | float64            | signed effect, **healthy → disease** (>0 = up in disease) |
| `padj`        | float64            | BH-adjusted p-value |
| `replicated`  | bool               | concordant sign & significant in **both** atlas B and C |
| `cd4_program` | string \| null     | optional CD4 program (naive/Tfh/Th1/Th17/Treg/…) |
| `source`      | string             | one of `both`, `B`, `C` |

## reversal_ranking.parquet   (Stage 2 output, Track Data — the spine)

| column           | dtype           | meaning |
|------------------|-----------------|---------|
| `disease`        | string          | disease label |
| `target_gene`    | string (HGNC)   | knocked-down gene |
| `context`        | string          | activation context: `rest`, `stim8`, `stim48` |
| `reversal_score` | float64         | signed connectivity; >0 = KD reverses disease |
| `emp_p`          | float64         | empirical p from label-shuffled null |
| `direction`      | string          | `reverses` or `worsens` |
| `rank`           | int64           | 1 = best reversal, per (disease) |

## cell2network I/O — `c2n_<disease>_<target>.json`   (Stage 3, Track Tool)

```json
{
  "target": "PTPN2",
  "disease": "RA",
  "context": "stim48",
  "subnetwork": { "nodes": [...], "edges": [{"source","target","sign","evidence"}...] },
  "intermediate_nodes": [{"gene","role","druggability","why"}],
  "mechanism_narrative": "...",
  "confidence": 0.0
}
```

## drug_candidates.parquet   (Stage 4 output, Track Tool)

| column         | dtype          | meaning |
|----------------|----------------|---------|
| `disease`      | string         | disease label |
| `node_gene`    | string (HGNC)  | nominated node (target or intermediate) the drug hits |
| `chembl_id`    | string         | ChEMBL molecule id |
| `drug_name`    | string         | preferred name |
| `moa`          | string         | mechanism of action (INHIBITOR/ANTAGONIST/…) |
| `max_phase`    | int64          | 4 = approved; -1 if unknown |
| `pchembl`      | float64        | best pChEMBL potency (≥6 preferred) |
| `direction_ok` | bool           | MoA matches the direction the node needs |

## validation_report.parquet   (Stage 5 output, either track)

| column                   | dtype           | meaning |
|--------------------------|-----------------|---------|
| `disease`                | string          | disease label |
| `drug_name`              | string          | drug |
| `self_consistency_score` | float64         | KD-of-target vs disease reversal (internal, strong) |
| `tahoe_reversal_score`   | float64 \| null | **DISABLED — always null.** Tahoe validation turned off per team decision. Column kept so the schema stays frozen if re-enabled. |
| `caveat`                 | string          | printed caveat |
