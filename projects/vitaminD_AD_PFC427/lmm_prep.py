
import pandas as pd, numpy as np, re
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
df=pd.read_parquet(f"{PROJ}/results/pfc427_percell_annotated.parquet")
ind=pd.read_csv(f"{PROJ}/data/individual_metadata_deidentified.tsv",sep="\t")
def age_mid(a):
    a=str(a).strip()
    if a.endswith("+"):
        try: return float(a[:-1])+2.0
        except: return np.nan
    m=re.match(r"\(?\s*(\d+)\s*,\s*(\d+)\s*[\]\)]?",a)
    if m: return (float(m.group(1))+float(m.group(2)))/2
    try: return float(a)
    except: return np.nan
ind["age"]=ind.age_death.map(age_mid)
df["Individual"]=df["Individual"].astype(str); ind["subject"]=ind["subject"].astype(str)
df=df[df.sex.isin(["male","female"]) & df.grp.isin(["AD","Control"])].copy()
df["age"]=df["Individual"].map(dict(zip(ind.subject,ind.age)))
df=df.dropna(subset=["age","Major_Cell_Type","score"])
df["AD"]=(df.grp=="AD").astype(int); df["male"]=(df.sex=="male").astype(int)
df["age_z"]=(df.age-df.age.mean())/df.age.std()
out=df[["score","Major_Cell_Type","Individual","AD","male","age_z"]].copy()
out.to_parquet(f"{PROJ}/results/pfc427_lmm_input.parquet")
print("LMM input rows:",len(out),"donors:",out.Individual.nunique(),"celltypes:",out.Major_Cell_Type.nunique(),flush=True)
print("PREP_DONE",flush=True)
