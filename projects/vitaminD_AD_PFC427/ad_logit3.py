
import pandas as pd, numpy as np, re, statsmodels.api as sm, statsmodels.formula.api as smf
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
print("age valid:",ind.age.notna().sum(),"of",len(ind),flush=True)
df["Individual"]=df["Individual"].astype(str); ind["subject"]=ind["subject"].astype(str)
df["Major_Cell_Type"]=df["Major_Cell_Type"].astype(str)
df=df[df.sex.isin(["male","female"]) & df.grp.isin(["AD","Control"])].copy()
df["age"]=df["Individual"].map(dict(zip(ind.subject,ind.age)))
df=df.dropna(subset=["age","Major_Cell_Type","score"])
pb=(df.groupby(["Individual","Major_Cell_Type"],observed=True)
      .agg(vitD_score=("score","mean"),sex=("sex","first"),age=("age","first"),
           grp=("grp","first"),n_cells=("score","size")).reset_index())
pb["AD"]=(pb.grp=="AD").astype(int); pb["male"]=(pb.sex=="male").astype(int)
pb["vitD_z"]=(pb.vitD_score-pb.vitD_score.mean())/pb.vitD_score.std()
pb["age_z"]=(pb.age-pb.age.mean())/pb.age.std()
print("pseudobulk rows:",len(pb),"donors:",pb.Individual.nunique(),"celltypes:",pb.Major_Cell_Type.nunique(),flush=True)
print("AD donors:",pb[pb.AD==1].Individual.nunique(),"Ctrl donors:",pb[pb.AD==0].Individual.nunique(),flush=True)
m=smf.glm("AD ~ male + age_z + C(Major_Cell_Type) + vitD_z",data=pb,family=sm.families.Binomial())
fit=m.fit(cov_type="cluster",cov_kwds={"groups":pb.Individual})
ci=fit.conf_int()
res=pd.DataFrame({"coef":fit.params,"se":fit.bse,"z":fit.tvalues,"p":fit.pvalues,
                  "OR":np.exp(fit.params),"OR_lo":np.exp(ci[0]),"OR_hi":np.exp(ci[1])})
res.to_csv(f"{PROJ}/results/pfc427_AD_logit_sex_age_celltype_vitD.csv")
pd.set_option("display.width",220,"display.max_columns",20)
print(res.round(4).to_string(),flush=True)
print("N obs:",int(fit.nobs),flush=True)
print("KEY vitD_z: OR=%.3f [%.3f,%.3f] p=%.3g"%(np.exp(fit.params.vitD_z),np.exp(ci.loc['vitD_z',0]),np.exp(ci.loc['vitD_z',1]),fit.pvalues.vitD_z),flush=True)
print("male: OR=%.3f [%.3f,%.3f] p=%.3g"%(np.exp(fit.params.male),np.exp(ci.loc['male',0]),np.exp(ci.loc['male',1]),fit.pvalues.male),flush=True)
print("age_z: OR=%.3f [%.3f,%.3f] p=%.3g"%(np.exp(fit.params.age_z),np.exp(ci.loc['age_z',0]),np.exp(ci.loc['age_z',1]),fit.pvalues.age_z),flush=True)
print("ALL_DONE",flush=True)
