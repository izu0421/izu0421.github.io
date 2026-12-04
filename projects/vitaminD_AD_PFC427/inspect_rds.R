
f="/data/yzy21/vitaminD_AD_PFC427/Vasculature_cells.rds"
x=readRDS(f)
cat("class:", class(x), "\n")
if(inherits(x,"Seurat")){ md=x@meta.data } else if(inherits(x,"SingleCellExperiment")){ md=as.data.frame(SummarizedExperiment::colData(x)) } else { md=tryCatch(as.data.frame(x@meta.data), error=function(e) head(x)) }
cat("meta cols:", paste(colnames(md), collapse=" | "), "\n")
cat("n_cells:", nrow(md), "\n")
cat("rownames sample:\n"); print(head(rownames(md),3))
cat("head:\n"); print(head(md,2))
