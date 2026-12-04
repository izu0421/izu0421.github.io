
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
res=pd.read_csv(f"{PROJ}/results/pfc427_vitD_score_sex_celltype.csv")
df=pd.read_parquet(f"{PROJ}/results/pfc427_percell_annotated.parquet")
df=df[df.sex.isin(["male","female"])&df.grp.isin(["AD","Control"])]
cts=sorted(res.cell_type.unique())
fig,(axA,axB)=plt.subplots(1,2,figsize=(13,5.2),gridspec_kw=dict(wspace=0.34))
y=np.arange(len(cts)); h=0.36
f=res[res.sex=="female"].set_index("cell_type").reindex(cts)
m=res[res.sex=="male"].set_index("cell_type").reindex(cts)
# A: donor-level Cohen's d (the correct test), female vs male
axA.barh(y+h/2,f.cohens_d_donor,h,color="#c0392b",label="female",edgecolor="0.3",lw=0.4)
axA.barh(y-h/2,m.cohens_d_donor,h,color="#2c6fbb",label="male",edgecolor="0.3",lw=0.4)
for yi in range(len(cts)):
    for r_,off,col in [(f.iloc[yi],h/2,"#a33"),(m.iloc[yi],-h/2,"#357")]:
        if pd.notna(r_.cohens_d_donor):
            star="✱" if r_.FDR_donor<0.05 else ("†" if r_.p_donor<0.05 else "")
            axA.text(r_.cohens_d_donor+(0.01 if r_.cohens_d_donor>=0 else -0.01),yi+off,star,va="center",ha="left" if r_.cohens_d_donor>=0 else "right",fontsize=8,color=col)
axA.set_yticks(y); axA.set_yticklabels(cts,fontsize=9); axA.axvline(0,color="0.4",lw=0.8)
axA.set_xlabel("Cohen's d, AD − Control  (donor-level, N=427)"); axA.legend(fontsize=8,frameon=False,loc="lower right")
axA.set_title("Vitamin D pathway score: AD effect by sex (donor-level)",fontsize=9.5,loc="left")
axA.text(0.02,0.02,"† nominal p<0.05;  ✱ FDR<0.05 (none survive)",transform=axA.transAxes,fontsize=6.5,color="0.35")
# panel_letter fallback
axA.text(-0.14,1.02,"a",transform=axA.transAxes,fontsize=13,fontweight="bold")
# B: donor pseudobulk scatter for the strongest nominal trends: female Inh + male Oli
def donor_pb(sex,ct):
    s=df[(df.sex==sex)&(df.Major_Cell_Type==ct)]
    return s.groupby(["Individual","grp"],observed=True).score.mean().reset_index()
panels=[("female","Inh"),("male","Oli")]
xpos=[0,1,2.5,3.5]; labs=[]
for i,(sex,ct) in enumerate(panels):
    pb=donor_pb(sex,ct)
    for j,g in enumerate(["Control","AD"]):
        vals=pb[pb.grp==g].score.values
        xj=xpos[i*2+j]+np.random.RandomState(0).normal(0,0.05,len(vals))
        axB.scatter(xj,vals,s=6,alpha=0.5,color="#c0392b" if sex=="female" else "#2c6fbb")
        axB.plot([xpos[i*2+j]-0.2,xpos[i*2+j]+0.2],[np.mean(vals)]*2,color="k",lw=1.5)
        labs.append(f"{sex[:1].upper()} {ct}\n{g}")
axB.set_xticks(xpos); axB.set_xticklabels(labs,fontsize=7)
axB.set_ylabel("Donor mean module score"); axB.set_title("Strongest nominal trends (per-donor means)",fontsize=9.5,loc="left")
axB.text(0.02,0.02,"female Inh d=-0.22 p=0.04; male Oli d=+0.28 p=0.02 (both ns after FDR)",transform=axB.transAxes,fontsize=6,color="0.35")
axB.text(-0.14,1.02,"b",transform=axB.transAxes,fontsize=13,fontweight="bold")
fig.suptitle("Sex-stratified vitamin D pathway module score, PFC427 (Mathys/ROSMAP, 2.33M nuclei, 427 donors)\n"
  "Opposite nominal directions by sex (female: lower in AD neurons; male: higher in AD glia) — none survive donor-level FDR",fontsize=8.6,y=1.01)
fig.savefig(f"{PROJ}/results/fig_pfc427_vitD_sex_diff.png",dpi=200,bbox_inches="tight")
print("saved fig")
