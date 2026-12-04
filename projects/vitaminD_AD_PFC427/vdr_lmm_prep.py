
import pandas as pd, numpy as np, re
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
sc=pd.read_parquet(f"{PROJ}/results/pfc427_vdr_response_scores_raw.parquet")  # obsnames + 3 scores
ann=pd.read_parquet(f"{PROJ}/results/pfc427_percell_annotated.parquet")        # has Individual, Major_Cell_Type, Cell_Type, sex, grp, and cell id
print("scores:",sc.shape,"ann:",ann.shape,flush=True)
print("ann cols:",list(ann.columns),flush=True)
# find the cell-id column in ann that matches obsnames
idcol=None
for cand in ["obsnames","cellName","cell","index"]:
    if cand in ann.columns: idcol=cand; break
if idcol is None:
    ann=ann.reset_index(); 
    idcol=[c for c in ann.columns if ann[c].astype(str).str.contains("-1").any()][0]
print("ann id col:",idcol,flush=True)
sc["obsnames"]=sc["obsnames"].astype(str); ann[idcol]=ann[idcol].astype(str)
m=sc.merge(ann, left_on="obsnames", right_on=idcol, how="inner")
print("merged:",m.shape,flush=True)
# age
ind=pd.read_csv(f"{PROJ}/data/individual_metadata_deidentified.tsv",sep="\t")
def age_mid(a):
    a=str(a).strip()
    if a.endswith("+"):
        try: return float(a[:-1])+2.0
        except: return np.nan
    z=re.match(r"\(?\s*(\d+)\s*,\s*(\d+)\s*[\]\)]?",a)
    if z: return (float(z.group(1))+float(z.group(2)))/2
    try: return float(a)
    except: return np.nan
ind["age"]=ind.age_death.map(age_mid); ind["subject"]=ind["subject"].astype(str)
m["Individual"]=m["Individual"].astype(str)
m["age"]=m["Individual"].map(dict(zip(ind.subject,ind.age)))
m=m[m.sex.isin(["male","female"]) & m.grp.isin(["AD","Control"])].dropna(subset=["age","Major_Cell_Type"])
m["AD"]=(m.grp=="AD").astype(int); m["male"]=(m.sex=="male").astype(int)
m["age_z"]=(m.age-m.age.mean())/m.age.std()
out=m[["score_panel","score_chea","score_canon","Major_Cell_Type","Cell_Type","Individual","AD","male","age_z"]].copy()
out.to_csv(f"{PROJ}/results/pfc427_vdr_lmm_input.csv",index=False)
print("LMM input:",out.shape,"donors:",out.Individual.nunique(),flush=True)
for s in ["score_panel","score_chea","score_canon"]:
    print(s,"mean AD=%.4f Ctrl=%.4f"%(out[out.AD==1][s].mean(),out[out.AD==0][s].mean()),flush=True)
print("PREP_DONE",flush=True)
