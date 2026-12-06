from pathlib import Path
import pandas as pd, pyarrow.parquet as pq
SP = Path("/rds/project/rds-C9woKbOCf2Y/yzy21/yy/tmp/claude-17679/-rfs-project-rfs-iCNyzSAaucw-yzy21-yy-structure-BEAM-comparison/0a2d9b22-f068-4227-8d6b-d9c9c6e56158/scratchpad")
print(pq.ParquetFile(SP/"atlas_cells.parquet").schema_arrow)
