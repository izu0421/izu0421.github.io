
suppressMessages({library(lme4);library(lmerTest)})
PROJ="/home/yzy21/yy/cs/vitaminD_AD_PFC427"
d=read.csv(file.path(PROJ,"results/pfc427_vdr_lmm_input.csv"))
d$Individual=factor(d$Individual)
scores=c("score_panel","score_chea","score_canon")
cat("loaded",nrow(d),"cells",nlevels(d$Individual),"donors\n"); flush.console()
fit_level=function(d, groupcol, min_ad=20, min_ctrl=20, min_cells=500){
  res=data.frame()
  for(sc in scores){
    for(ct in unique(d[[groupcol]])){
      s=d[d[[groupcol]]==ct,]
      nad=length(unique(s$Individual[s$AD==1])); nct=length(unique(s$Individual[s$AD==0]))
      if(nad<min_ad || nct<min_ctrl || nrow(s)<min_cells) next
      s$y=s[[sc]]
      m=tryCatch(lmer(y ~ AD + male + age_z + (1|Individual), data=s, REML=TRUE,
                      control=lmerControl(optimizer="bobyqa")), error=function(e) NULL)
      if(is.null(m)) next
      ad=summary(m)$coefficients["AD",]
      res=rbind(res,data.frame(score=sc,cell_type=ct,n_cells=nrow(s),n_donor=length(unique(s$Individual)),
        AD_beta=ad["Estimate"],AD_se=ad["Std. Error"],AD_df=ad["df"],AD_t=ad["t value"],AD_p=ad["Pr(>|t|)"]))
    }
  }
  res$AD_FDR=ave(res$AD_p, res$score, FUN=function(p) p.adjust(p,method="BH"))
  res
}
major=fit_level(d,"Major_Cell_Type"); major=major[order(major$score,major$AD_p),]
write.csv(major,file.path(PROJ,"results/pfc427_vdr_lmm_major.csv"),row.names=FALSE)
cat("=== MAJOR ===\n"); print(major,row.names=FALSE)
finer=fit_level(d,"Cell_Type"); finer=finer[order(finer$score,finer$AD_p),]
write.csv(finer,file.path(PROJ,"results/pfc427_vdr_lmm_finer.csv"),row.names=FALSE)
cat("=== FINER n_FDR_sig per score ===\n")
for(sc in scores) cat(sc, sum(finer$AD_FDR[finer$score==sc]<0.05,na.rm=TRUE),"of",sum(finer$score==sc),"\n")
cat("ALL_DONE\n")
