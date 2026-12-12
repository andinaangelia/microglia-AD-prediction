
suppressPackageStartupMessages({
    library(edgeR)
    library(Matrix)
})

args <- commandArgs(trailingOnly = TRUE)

count_path <- args[1]
sample_path <- args[2]
gene_path <- args[3]
output_path <- args[4]
summary_path <- args[5]

# Read input files
counts <- readMM(count_path)
counts <- as.matrix(counts)

samples <- read.csv(sample_path, stringsAsFactors = FALSE)
genes <- read.csv(gene_path, stringsAsFactors = FALSE)

rownames(samples) <- samples$sample_id
rownames(genes) <- genes$feature_id

# Ensure count matrix dimensions and metadata are aligned
stopifnot(ncol(counts) == nrow(samples))
stopifnot(nrow(counts) == nrow(genes))

colnames(counts) <- samples$sample_id
rownames(counts) <- genes$feature_id

# Set explicit reference categories
samples$dataset_id <- factor(samples$dataset_id)
samples$sex <- factor(samples$sex, levels = c("female", "male"))
samples$project_label <- factor(
    samples$project_label,
    levels = c("Control", "AD")
)

design <- model.matrix(
    ~ dataset_id + sex + project_label,
    data = samples
)

if (qr(design)$rank != ncol(design)) {
    stop("Design matrix is not full rank.")
}

if (!("project_labelAD" %in% colnames(design))) {
    stop("Could not find project_labelAD coefficient.")
}

# Create edgeR object and filter low-expression genes
y <- DGEList(
    counts = counts,
    samples = samples,
    genes = genes
)

keep <- filterByExpr(y, design = design)
y <- y[keep, , keep.lib.sizes = FALSE]

# TMM normalization and quasi-likelihood differential expression
y <- calcNormFactors(y, method = "TMM")
y <- estimateDisp(y, design, robust = TRUE)

fit <- glmQLFit(y, design, robust = TRUE)
qlf <- glmQLFTest(fit, coef = "project_labelAD")

result <- topTags(qlf, n = Inf, sort.by = "PValue")$table
result$feature_id <- rownames(result)

result$gene_symbol <- genes$gene_symbol[
    match(result$feature_id, genes$feature_id)
]

result <- result[, c(
    "feature_id", "gene_symbol",
    "logFC", "logCPM", "F",
    "PValue", "FDR"
)]

write.csv(result, output_path, row.names = FALSE)

summary_lines <- c(
    paste("Total donors:", nrow(samples)),
    paste("AD donors:", sum(samples$project_label == "AD")),
    paste("Control donors:", sum(samples$project_label == "Control")),
    paste("Female donors:", sum(samples$sex == "female")),
    paste("Male donors:", sum(samples$sex == "male")),
    paste("Genes before filtering:", nrow(counts)),
    paste("Genes retained:", sum(keep)),
    paste("Design columns:", paste(colnames(design), collapse = ", ")),
    paste("Significant genes (FDR < 0.05):", sum(result$FDR < 0.05, na.rm = TRUE))
)

writeLines(summary_lines, summary_path)
cat(paste(summary_lines, collapse = "\n"), "\n")
