
import pandas as pd, numpy as np, statsmodels.api as sm, statsmodels.formula.api as smf
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
df=pd.read_parquet(f"{PROJ}/results/pfc427_percell_annotated.parquet")
ind=pd.read_csv(f"{PROJ}/data/individual_metadata_deidentified.tsv",sep="\t")
# age_death: '90+' -> 90 ; numeric
def agenum(a):
    a=str(a).strip()
    if a.endswith("+"): a=a[:-1]
    try: return float(a)
    except: return np.nan
ind["age"]=ind["age_death"].map(agenum)
age_map=dict(zip(ind["subject"],ind["age"]))
df=df[df.sex.isin(["male","female"]) & df.grp.isin(["AD","Control"])].copy()
df["age"]=df["Individual"].map(age_map)
df=df.dropna(subset=["age","Major_Cell_Type"])
# donor x cell-type pseudobulk: mean vitD score
pb=(df.groupby(["Individual","Major_Cell_Type"],observed=True)
      .agg(vitD_score=("score","mean"),
           sex=("sex","first"), age=("age","first"), grp=("grp","first"),
           n_cells=("score","size")).reset_index())
pb["AD"]=(pb.grp=="AD").astype(int)
pb["male"]=(pb.sex=="male").astype(int)
# z-score continuous predictors for interpretable ORs
pb["vitD_z"]=(pb.vitD_score-pb.vitD_score.mean())/pb.vitD_score.std()
pb["age_z"]=(pb.age-pb.age.mean())/pb.age.std()
print("pseudobulk rows:",len(pb),"donors:",pb.Individual.nunique(),"celltypes:",pb.Major_Cell_Type.nunique())
# logistic GLM with cluster-robust SE by donor
m=smf.glm("AD ~ male + age_z + C(Major_Cell_Type) + vitD_z", data=pb, family=sm.families.Binomial())
fit=m.fit(cov_type="cluster", cov_kwds={"groups":pb["Individual"]})
res=pd.DataFrame({"coef":fit.params,"se":fit.bse,"z":fit.tvalues,"p":fit.pvalues,
                  "OR":np.exp(fit.params),"OR_lo":np.exp(fit.conf_int()[0]),"OR_hi":np.exp(fit.conf_int()[1])})
res.to_csv(f"{PROJ}/results/pfc427_AD_logit_sex_age_celltype_vitD.csv")
pd.set_option("display.width",200,"display.max_columns",20)
print(res.round(4).to_string())
print("\nN obs:",int(fit.nobs),"| model: AD ~ male + age_z + C(cell_type) + vitD_z, cluster-robust by donor")
print("vitD_z OR=%.3f [%.3f, %.3f] p=%.3g"%(np.exp(fit.params["vitD_z"]),np.exp(fit.conf_int().loc["vitD_z",0]),np.exp(fit.conf_int().loc["vitD_z",1]),fit.pvalues["vitD_z"]))
