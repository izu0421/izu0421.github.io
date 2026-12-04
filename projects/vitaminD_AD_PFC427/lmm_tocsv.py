
import pandas as pd
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
d=pd.read_parquet(f"{PROJ}/results/pfc427_lmm_input.parquet")
d.to_csv(f"{PROJ}/results/pfc427_lmm_input.csv",index=False)
print("CSV rows:",len(d),flush=True); print("CSV_DONE",flush=True)
