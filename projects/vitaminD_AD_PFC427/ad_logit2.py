
import pandas as pd, numpy as np, statsmodels.api as sm, statsmodels.formula.api as smf, sys
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
df=pd.read_parquet(f"{PROJ}/results/pfc427_percell_annotated.parquet")
ind=pd.read_csv(f"{PROJ}/data/individual_metadata_deidentified.tsv",sep="\t")
# robust age parse
def agenum(a):
    a=str(a).strip()
    if a in ("","nan","NA","None"): return np.nan
    if a.endswith("+"): a=a[:-1]
    try: return float(a)
    except: return np.nan
ind["age"]=ind.age_death.map(agenum)
print("age_death uniques:",list(ind.age_death.astype(str).unique())[:15],flush=True)
print("age valid:",ind.age.notna().sum(),"of",len(ind),flush=True)
# force str keys (parquet may store categoricals)
df["Individual"]=df["Individual"].astype(str)
ind["subject"]=ind["subject"].astype(str)
df["Major_Cell_Type"]=df["Major_Cell_Type"].astype(str)
df=df[df.sex.isin(["male","female"]) & df.grp.isin(["AD","Control"])].copy()
amap=dict(zip(ind.subject,ind.age))
df["age"]=df["Individual"].map(amap)
print("cells with age after map:",df.age.notna().sum(),"of",len(df),
      "| donors w/ age:",df.loc[df.age.notna(),"Individual"].nunique(),flush=True)
df=df.dropna(subset=["age","Major_Cell_Type","score"])
pb=(df.groupby(["Individual","Major_Cell_Type"],observed=True)
      .agg(vitD_score=("score","mean"),sex=("sex","first"),age=("age","first"),
           grp=("grp","first"),n_cells=("score","size")).reset_index())
pb["AD"]=(pb.grp=="AD").astype(int); pb["male"]=(pb.sex=="male").astype(int)
for col in ["vitD_score","age"]:
    pb[col.replace("vitD_score","vitD")+"_z" if col=="vitD_score" else "age_z"]=(pb[col]-pb[col].mean())/pb[col].std()
pb=pb.dropna(subset=["vitD_z","age_z","male","AD","Major_Cell_Type"])
print("pseudobulk rows:",len(pb),"donors:",pb.Individual.nunique(),"celltypes:",pb.Major_Cell_Type.nunique(),flush=True)
assert len(pb)>0 and pb.vitD_z.notna().all() and pb.age_z.notna().all(),"empty/NaN design"
m=smf.glm("AD ~ male + age_z + C(Major_Cell_Type) + vitD_z",data=pb,family=sm.families.Binomial())
fit=m.fit(cov_type="cluster",cov_kwds={"groups":pb.Individual})
ci=fit.conf_int()
res=pd.DataFrame({"coef":fit.params,"se":fit.bse,"z":fit.tvalues,"p":fit.pvalues,
                  "OR":np.exp(fit.params),"OR_lo":np.exp(ci[0]),"OR_hi":np.exp(ci[1])})
res.to_csv(f"{PROJ}/results/pfc427_AD_logit_sex_age_celltype_vitD.csv")
pd.set_option("display.width",200,"display.max_columns",20)
print(res.round(4).to_string(),flush=True)
print("N obs:",int(fit.nobs),flush=True)
print("vitD_z: OR=%.3f [%.3f,%.3f] p=%.3g"%(np.exp(fit.params.vitD_z),np.exp(ci.loc["vitD_z",0]),np.exp(ci.loc["vitD_z",1]),fit.pvalues.vitD_z),flush=True)
print("male: OR=%.3f p=%.3g | age_z: OR=%.3f p=%.3g"%(np.exp(fit.params.male),fit.pvalues.male,np.exp(fit.params.age_z),fit.pvalues.age_z),flush=True)
print("ALL_DONE",flush=True)
