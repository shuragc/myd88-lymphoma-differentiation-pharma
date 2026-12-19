options(stringsAsFactors = FALSE)
bdir <- "data/wp7_pharma/BloodCancerMultiOmics2017/data"
odir <- "data/wp8_extended"
dir.create(odir, recursive = TRUE, showWarnings = FALSE)

load(file.path(bdir, "patmeta.RData"))
load(file.path(bdir, "mutCOM.RData"))
load(file.path(bdir, "dds.RData"))
load(file.path(bdir, "methData.RData"))

ad_mut <- attr(mutCOM, "assayData")
mut_bin <- get("binary", envir = ad_mut)

pm_out <- patmeta
pm_out$PatID <- rownames(patmeta)
write.csv(pm_out, file.path(odir, "PACE_patmeta.csv"), row.names = FALSE)
mut_df <- as.data.frame(mut_bin)
mut_df$PatID <- rownames(mut_bin)
write.csv(mut_df, file.path(odir, "PACE_mutCOM_binary.csv"), row.names = FALSE)

extract_assays_list <- function(se_obj) {
  a <- attr(se_obj, "assays")
  if (is.null(a)) return(NULL)
  xd <- attr(a, ".xData")
  if (!is.null(xd) && is.environment(xd)) {
    objs <- ls(xd, all.names = TRUE)
    cat("  assays .xData keys:", paste(objs, collapse = ", "), "\n")
    d <- get("data", envir = xd)
    if (!is.null(attr(d, "listData"))) return(attr(d, "listData"))
    if (is.list(d)) return(d)
  }
  d <- attr(a, "data")
  if (!is.null(d)) {
    if (!is.null(attr(d, "listData"))) return(attr(d, "listData"))
    if (is.list(d)) return(d)
  }
  return(NULL)
}

cat("=== dds (Bulk RNA-seq) ===\n")
lst <- extract_assays_list(dds)
cat("assay names:", paste(names(lst), collapse = ", "), "\n")
cnt <- lst[[1]]
cat("counts dim:", dim(cnt), "\n")
cat("first 5 rows:", paste(head(rownames(cnt), 5), collapse = ", "), "\n")
cat("first 5 cols:", paste(head(colnames(cnt), 5), collapse = ", "), "\n")

cd <- attr(dds, "colData")
cd_list <- attr(cd, "listData")
cd_df <- as.data.frame(lapply(cd_list, function(x) if (is.factor(x) || is.vector(x)) as.character(x) else rep(NA, length(x))))
rownames(cd_df) <- if (!is.null(attr(cd, "rownames"))) attr(cd, "rownames") else colnames(cnt)
cd_df$SampleID <- rownames(cd_df)
write.csv(cd_df, file.path(odir, "PACE_dds_colData.csv"), row.names = FALSE)

# Extract gene annotations from rowRanges
gene_meta <- data.frame(gene_id = rownames(cnt))
rr <- attr(dds, "rowRanges")
if (!is.null(rr)) {
  em <- attr(rr, "elementMetadata")
  if (!is.null(em) && !is.null(attr(em, "listData"))) {
    eml <- attr(em, "listData")
    cat("rowRanges metadata cols:", paste(names(eml), collapse = ", "), "\n")
    for (nm in names(eml)) {
      v <- eml[[nm]]
      if (length(v) == nrow(cnt) && (is.atomic(v) || is.factor(v))) {
        gene_meta[[nm]] <- as.character(v)
      }
    }
  }
}
write.csv(gene_meta, file.path(odir, "PACE_dds_gene_meta.csv"), row.names = FALSE)
gz1 <- gzfile(file.path(odir, "PACE_dds_counts.tsv.gz"), "wt")
write.table(cnt, gz1, sep = "\t", quote = FALSE, col.names = NA)
close(gz1)
cat("Exported PACE_dds_counts.tsv.gz successfully!\n")

cat("\n=== methData (DNA methylation) ===\n")
cat("methData attrs:", paste(names(attributes(methData)), collapse = ", "), "\n")
ml <- extract_assays_list(methData)
if (!is.null(ml)) {
  cat("methData assay names:", paste(names(ml), collapse = ", "), "\n")
  m <- ml[[1]]
  cat("meth dim:", dim(m), "\n")
  cat("meth first 5 rows:", paste(head(rownames(m), 5), collapse = ", "), "\n")
  cat("meth first 5 cols:", paste(head(colnames(m), 5), collapse = ", "), "\n")
  mcd <- attr(methData, "colData")
  if (!is.null(mcd) && !is.null(attr(mcd, "listData"))) {
    mcd_list <- attr(mcd, "listData")
    mcd_df <- as.data.frame(lapply(mcd_list, function(x) if (is.factor(x) || is.vector(x)) as.character(x) else rep(NA, length(x))))
    rownames(mcd_df) <- if (!is.null(attr(mcd, "rownames"))) attr(mcd, "rownames") else colnames(m)
    mcd_df$SampleID <- rownames(mcd_df)
    cat("meth colData cols:", paste(colnames(mcd_df), collapse = ", "), "\n")
    print(head(mcd_df, 3))
    write.csv(mcd_df, file.path(odir, "PACE_meth_colData.csv"), row.names = FALSE)
  }
  ovm <- intersect(colnames(m), rownames(patmeta))
  cat("meth overlap patmeta:", length(ovm), "\n")
  print(table(patmeta[ovm, "Diagnosis"], useNA = "ifany"))
  ovm2 <- intersect(ovm, rownames(mut_bin))
  cat("meth Diagnosis x MYD88:\n")
  print(table(patmeta[ovm2, "Diagnosis"], mut_bin[ovm2, "MYD88"], useNA = "ifany"))
  # row metadata
  m_gm <- data.frame(CpG = rownames(m))
  em <- attr(methData, "elementMetadata")
  if (!is.null(em) && !is.null(attr(em, "listData"))) {
    eml <- attr(em, "listData")
    cat("meth elementMetadata cols:", paste(names(eml), collapse = ", "), "\n")
    for (nm in names(eml)) {
      v <- eml[[nm]]
      if (length(v) == nrow(m) && (is.atomic(v) || is.factor(v))) {
        m_gm[[nm]] <- as.character(v)
      }
    }
  }
  write.csv(m_gm, file.path(odir, "PACE_meth_rowMeta.csv"), row.names = FALSE)
  gz2 <- gzfile(file.path(odir, "PACE_meth_matrix.tsv.gz"), "wt")
  write.table(round(m, 5), gz2, sep = "\t", quote = FALSE, col.names = NA)
  close(gz2)
  cat("Exported PACE_meth_matrix.tsv.gz successfully!\n")
}
