
suppressMessages({library(lme4);library(lmerTest)})
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
d=read.csv(file.path(PROJ,"results/pfc427_lmm_finer_input.csv"))
d$Individual=factor(d$Individual); d$Cell_Type=factor(d$Cell_Type)
cts=levels(d$Cell_Type)
res=data.frame()
for(ct in cts){
  s=d[d$Cell_Type==ct,]
  m=tryCatch(lmer(score ~ AD + male + age_z + (1|Individual), data=s, REML=TRUE,
                  control=lmerControl(optimizer="bobyqa")), error=function(e) NULL)
  if(is.null(m)){cat(ct," FAILED\n");next}
  ad=summary(m)$coefficients["AD",]
  res=rbind(res,data.frame(cell_type=ct,major=s$Major_Cell_Type[1],n_cells=nrow(s),n_donor=length(unique(s$Individual)),
     AD_beta=ad["Estimate"],AD_se=ad["Std. Error"],AD_df=ad["df"],AD_t=ad["t value"],AD_p=ad["Pr(>|t|)"]))
  cat(sprintf("%-28s n=%7d | beta=%+.5f p=%.3g\n",ct,nrow(s),ad["Estimate"],ad["Pr(>|t|)"]))
}
res$AD_FDR=p.adjust(res$AD_p,method="BH")
res=res[order(res$AD_p),]
write.csv(res,file.path(PROJ,"results/pfc427_lmm_finer_percelltype_vitD.csv"),row.names=FALSE)
cat("=== TOP 12 by p ===\n"); print(head(res,12),row.names=FALSE)
cat("n_FDR_sig:",sum(res$AD_FDR<0.05),"\n")
cat("ALL_DONE\n")
