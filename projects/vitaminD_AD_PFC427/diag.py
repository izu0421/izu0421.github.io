
import pandas as pd, numpy as np, statsmodels.api as sm, statsmodels.formula.api as smf
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
df=pd.read_parquet(f"{PROJ}/results/pfc427_percell_annotated.parquet")
ind=pd.read_csv(f"{PROJ}/data/individual_metadata_deidentified.tsv",sep="\t")
print("ind cols:",list(ind.columns))
print("age_death dtype:",ind.age_death.dtype,"| sample:",list(ind.age_death.astype(str).unique()[:12]))
print("age_death n_null:",ind.age_death.isna().sum(),"of",len(ind))
def agenum(a):
    a=str(a).strip()
    if a in ("","nan","NA","None"): return np.nan
    if a.endswith("+"): a=a[:-1]
    try: return float(a)
    except: return np.nan
ind["age"]=ind.age_death.map(agenum)
print("age valid after parse:",ind.age.notna().sum(),"of",len(ind))
# check subject overlap
subj=set(ind.subject.astype(str)); donors=set(df.Individual.astype(str))
print("donor overlap ind.subject vs df.Individual:",len(subj & donors),"| df donors:",len(donors),"| ind subj:",len(subj))
