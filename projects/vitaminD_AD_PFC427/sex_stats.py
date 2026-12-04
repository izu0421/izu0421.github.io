
import pandas as pd, numpy as np
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
df=pd.read_parquet(f"{PROJ}/results/pfc427_percell_annotated.parquet")
df=df[df.sex.isin(["male","female"]) & df.grp.isin(["AD","Control"])].copy()
def cohend(x,y):
    nx,ny=len(x),len(y)
    if nx<2 or ny<2: return np.nan
    s=np.sqrt(((nx-1)*x.var(ddof=1)+(ny-1)*y.var(ddof=1))/(nx+ny-2))
    return (x.mean()-y.mean())/s if s>0 else np.nan
cts=sorted(df.Major_Cell_Type.dropna().unique())
rows=[]
for sex in ["female","male"]:
    for ct in cts:
        sub=df[(df.sex==sex)&(df.Major_Cell_Type==ct)]
        adv=sub[sub.grp=="AD"].score.values; cov=sub[sub.grp=="Control"].score.values
        if len(adv)<20 or len(cov)<20: continue
        p=mannwhitneyu(adv,cov,alternative="two-sided")[1]; d=cohend(pd.Series(adv),pd.Series(cov))
        # donor-level pseudobulk
        db=sub.groupby(["Individual","grp"],observed=True).score.mean().reset_index()
        ad_d=db[db.grp=="AD"].score.values; co_d=db[db.grp=="Control"].score.values
        if len(ad_d)>=3 and len(co_d)>=3:
            pdv=mannwhitneyu(ad_d,co_d,alternative="two-sided")[1]; dd=cohend(pd.Series(ad_d),pd.Series(co_d))
        else: pdv,dd=np.nan,np.nan
        rows.append(dict(sex=sex,cell_type=ct,n_AD=len(adv),n_Ctrl=len(cov),
                         n_AD_donor=len(ad_d),n_Ctrl_donor=len(co_d),
                         cohens_d_cell=d,p_cell=p,cohens_d_donor=dd,p_donor=pdv,
                         mean_AD=adv.mean(),mean_Ctrl=cov.mean()))
res=pd.DataFrame(rows)
res["FDR_cell"]=multipletests(res.p_cell,method="fdr_bh")[1]
m=res.p_donor.notna()
res.loc[m,"FDR_donor"]=multipletests(res.loc[m,"p_donor"],method="fdr_bh")[1]
res.to_csv(f"{PROJ}/results/pfc427_vitD_score_sex_celltype.csv",index=False)
# overall per-sex
ov=df.groupby(["sex","grp"],observed=True).score.mean().unstack()
print("OVERALL per-sex mean score:\n", ov.to_string())
print("\nDONOR-level sig (FDR_donor<0.05):")
sig=res[res.FDR_donor<0.05].sort_values("cohens_d_donor")
print(sig[["sex","cell_type","n_AD_donor","n_Ctrl_donor","cohens_d_donor","p_donor","FDR_donor"]].to_string(index=False) if len(sig) else "  NONE")
print("\nFULL TABLE:")
print(res[["sex","cell_type","n_AD_donor","n_Ctrl_donor","cohens_d_cell","FDR_cell","cohens_d_donor","p_donor","FDR_donor"]].round(4).to_string(index=False))
