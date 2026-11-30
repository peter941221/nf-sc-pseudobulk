export_seurat_10x <- function(input, outdir, assay = "RNA", label_column = "cell_type") {
  if (!requireNamespace("SeuratObject", quietly = TRUE) ||
      utils::packageVersion("SeuratObject") < "5.0.1") {
    stop("Install SeuratObject 5.0.1 or later to read the Seurat RDS.")
  }
  if (file.exists(outdir)) {
    stop("Output path already exists: ", outdir)
  }
  object <- readRDS(input)
  if (!inherits(object, "Seurat") || !assay %in% SeuratObject::Assays(object)) {
    stop("The RDS must contain a Seurat object with assay: ", assay)
  }
  assay_data <- object[[assay]]
  layers <- SeuratObject::Layers(assay_data, search = NA)
  if (!"counts" %in% layers || any(startsWith(layers, "counts."))) {
    stop("Provide one joined raw counts layer in assay: ", assay)
  }
  counts <- SeuratObject::LayerData(assay_data, layer = "counts")
  if (!inherits(counts, "Matrix")) {
    counts <- Matrix::Matrix(counts, sparse = TRUE)
  }
  counts <- methods::as(methods::as(counts, "dMatrix"), "CsparseMatrix")
  values <- counts@x
  if (any(!is.finite(values)) ||
      any(values < 0 | values != floor(values) | values > .Machine$integer.max)) {
    stop("The counts layer must contain finite, nonnegative, signed 32-bit integer counts.")
  }
  counts <- Matrix::drop0(counts)
  genes <- rownames(counts)
  barcodes <- colnames(counts)
  for (ids in list(genes, barcodes)) {
    if (!length(ids) || anyNA(ids) || any(!nzchar(trimws(ids))) || anyDuplicated(ids) ||
        any(grepl("[\t\r\n]", ids))) {
      stop("Feature IDs and cell barcodes must be unique, nonempty, and single-line.")
    }
  }
  metadata <- object[[]]
  if (!label_column %in% names(metadata) || !all(barcodes %in% rownames(metadata))) {
    stop("Cell metadata must provide ", label_column, " for every count barcode.")
  }
  labels <- as.character(metadata[barcodes, label_column, drop = TRUE])
  if (anyNA(labels) || any(!nzchar(trimws(labels)))) {
    stop("Cell type labels must be nonempty for every count barcode.")
  }

  parent <- dirname(outdir)
  dir.create(parent, recursive = TRUE, showWarnings = FALSE)
  staging <- tempfile(".seurat-export-", tmpdir = parent)
  if (!dir.create(staging)) {
    stop("Could not create a staging directory in: ", parent)
  }
  on.exit(unlink(staging, recursive = TRUE))
  matrix_path <- file.path(staging, "matrix.mtx")
  if (length(counts@x)) {
    Matrix::writeMM(counts, matrix_path)
  } else {
    # Matrix writes empty sparse matrices as pattern files, which have no integer values.
    writeLines(c("%%MatrixMarket matrix coordinate integer general",
                 paste(nrow(counts), ncol(counts), 0)), matrix_path)
  }
  utils::write.table(
    barcodes, file.path(staging, "barcodes.tsv"), sep = "\t",
    row.names = FALSE, col.names = FALSE, qmethod = "double", fileEncoding = "UTF-8"
  )
  utils::write.table(
    data.frame(genes, genes, "Gene Expression"), file.path(staging, "features.tsv"),
    sep = "\t", row.names = FALSE, col.names = FALSE, qmethod = "double", fileEncoding = "UTF-8"
  )
  utils::write.csv(
    data.frame(barcode = barcodes, cell_type = labels),
    file.path(staging, "annotations.csv"), row.names = FALSE, fileEncoding = "UTF-8"
  )
  if (file.exists(outdir) || !file.rename(staging, outdir)) {
    stop("Could not publish Seurat export to: ", outdir)
  }
  invisible(outdir)
}

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L || length(args) > 4L) {
  stop("Usage: Rscript scripts/export_seurat_10x.R INPUT.rds OUTDIR [ASSAY] [LABEL_COLUMN]")
}
result <- do.call(export_seurat_10x, as.list(args))
cat("Prepared 10x input and annotations in ", result, "\n", sep = "")
