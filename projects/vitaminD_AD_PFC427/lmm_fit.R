
suppressMessages({library(arrow);library(lme4);library(lmerTest)})
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
d=as.data.frame(read_parquet(file.path(PROJ,"results/pfc427_lmm_input.parquet")))
d$Individual=factor(d$Individual); d$Major_Cell_Type=factor(d$Major_Cell_Type)
cts=levels(d$Major_Cell_Type)
res=data.frame()
for(ct in cts){
  s=d[d$Major_Cell_Type==ct,]
  m=tryCatch(lmer(score ~ AD + male + age_z + (1|Individual), data=s, REML=TRUE,
                  control=lmerControl(optimizer="bobyqa")), error=function(e) NULL)
  if(is.null(m)){cat(ct,"FAILED\n");next}
  co=summary(m)$coefficients
  ad=co["AD",]
  res=rbind(res,data.frame(cell_type=ct,n_cells=nrow(s),n_donor=length(unique(s$Individual)),
     AD_beta=ad["Estimate"],AD_se=ad["Std. Error"],AD_df=ad["df"],AD_t=ad["t value"],AD_p=ad["Pr(>|t|)"]))
  cat(sprintf("%s: n=%d cells, %d donors | AD beta=%.5f se=%.5f df=%.0f t=%.2f p=%.3g\n",
      ct,nrow(s),length(unique(s$Individual)),ad["Estimate"],ad["Std. Error"],ad["df"],ad["t value"],ad["Pr(>|t|)"]))
}
res$AD_FDR=p.adjust(res$AD_p,method="BH")
write.csv(res,file.path(PROJ,"results/pfc427_lmm_percelltype_vitD.csv"),row.names=FALSE)
cat("=== FINAL ===\n"); print(res)
# also pooled model with celltype fixed + donor random
mp=lmer(score ~ AD + male + age_z + Major_Cell_Type + (1|Individual), data=d, REML=TRUE, control=lmerControl(optimizer="bobyqa"))
cop=summary(mp)$coefficients["AD",]
cat(sprintf("POOLED AD: beta=%.5f se=%.5f df=%.0f t=%.2f p=%.3g\n",cop["Estimate"],cop["Std. Error"],cop["df"],cop["t value"],cop["Pr(>|t|)"]))
cat("ALL_DONE\n")
