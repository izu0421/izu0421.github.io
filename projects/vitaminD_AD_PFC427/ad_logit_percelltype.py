
import pandas as pd, numpy as np, re, statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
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
df["Major_Cell_Type"]=df["Major_Cell_Type"].astype(str)
df=df[df.sex.isin(["male","female"]) & df.grp.isin(["AD","Control"])].copy()
df["age"]=df["Individual"].map(dict(zip(ind.subject,ind.age)))
df=df.dropna(subset=["age","Major_Cell_Type","score"])
# donor x cell-type pseudobulk
pb=(df.groupby(["Individual","Major_Cell_Type"],observed=True)
      .agg(vitD_score=("score","mean"),sex=("sex","first"),age=("age","first"),
           grp=("grp","first"),n_cells=("score","size")).reset_index())
pb["AD"]=(pb.grp=="AD").astype(int); pb["male"]=(pb.sex=="male").astype(int)
# z-score age GLOBALLY (comparable across celltypes); z-score vitD WITHIN celltype (per-celltype scale)
pb["age_z"]=(pb.age-pb.age.mean())/pb.age.std()
rows=[]
for ct,g in pb.groupby("Major_Cell_Type"):
    g=g.copy()
    g["vitD_z"]=(g.vitD_score-g.vitD_score.mean())/g.vitD_score.std()
    try:
        fit=smf.glm("AD ~ male + age_z + vitD_z",data=g,family=sm.families.Binomial()).fit()
        ci=fit.conf_int()
        rows.append(dict(cell_type=ct,n_donor=len(g),n_AD=int(g.AD.sum()),n_Ctrl=int((1-g.AD).sum()),
            vitD_OR=np.exp(fit.params.vitD_z),vitD_lo=np.exp(ci.loc["vitD_z",0]),vitD_hi=np.exp(ci.loc["vitD_z",1]),vitD_p=fit.pvalues.vitD_z,
            male_OR=np.exp(fit.params.male),male_p=fit.pvalues.male,
            age_OR=np.exp(fit.params.age_z),age_p=fit.pvalues.age_z))
    except Exception as e:
        rows.append(dict(cell_type=ct,n_donor=len(g),err=str(e)[:60]))
res=pd.DataFrame(rows)
res["vitD_FDR"]=np.nan
mask=res.vitD_p.notna()
res.loc[mask,"vitD_FDR"]=multipletests(res.loc[mask,"vitD_p"],method="fdr_bh")[1]
res=res.sort_values("vitD_p")
res.to_csv(f"{PROJ}/results/pfc427_AD_logit_percelltype_vitD.csv",index=False)
pd.set_option("display.width",240,"display.max_columns",25)
print(res.round(4).to_string(index=False),flush=True)
print("\nADJUSTED vitD_z OR per cell type (AD ~ male + age_z + vitD_z, one row/donor):",flush=True)
for _,r in res.iterrows():
    if pd.notna(r.get("vitD_p",np.nan)):
        print("  %-4s n=%d(AD %d/Ctrl %d): vitD OR=%.3f [%.3f,%.3f] p=%.3g FDR=%.3g"%(
          r.cell_type,r.n_donor,r.n_AD,r.n_Ctrl,r.vitD_OR,r.vitD_lo,r.vitD_hi,r.vitD_p,r.vitD_FDR),flush=True)
print("ALL_DONE",flush=True)
