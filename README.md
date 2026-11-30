# nf-sc-pseudobulk

A reproducible Nextflow workflow for donor-level pseudo-bulk preparation and two-condition differential expression from annotated single-cell RNA sequencing (scRNA-seq) samples. Pseudo-bulk means adding the raw gene counts from cells that belong to the same biological donor, condition, and cell type. The donor remains the statistical replicate, so a donor with many cells does not count as many independent samples.

The workflow validates inputs, reports per-sample and per-cell-type quality control (QC), aggregates raw integer counts per donor, and can run per-cell-type differential expression with paired-donor, independent-donor, and estimability checks. Differential expression means testing whether donor-level gene counts differ between two conditions. It does not perform normalization (adjusting counts for library size), integration (aligning samples while accounting for technical variation), cell annotation (assigning biological cell labels), or pathway analysis (grouping results by biological pathways).

## Data flow

```text
sample sheet + one annotated H5AD file per sample
                    |
                    v
       validate sample metadata and raw counts
                    |
                    v
     summarize sample x cell-type QC metrics
                    |
                    v
       exclude groups below the configured cell threshold
                    |
                    v
 aggregate raw counts by donor x condition x cell type
                    |
                    v
 donor design checks + differential expression
                    |
                    v
 Matrix Market counts + results + QC and run summary
```

## Input contract

Each row represents one biological sample. H5AD is the AnnData file format for storing a cell-by-gene matrix together with cell and gene metadata. The H5AD file must be in the same directory as the sample sheet, and the `input` value must be its file name. Nextflow stages the declared files by making them available in a task's temporary working directory, so this v0.1 contract keeps input paths stable during execution.

The H5AD object's `layers` collection stores alternate cell-by-gene matrices. It must contain integer, non-negative raw counts in `layers['counts']`. Raw counts are the original integer gene-read totals before normalization or integration. Each cell must also have a non-empty label in `obs['cell_type']`. All samples must use the same unique feature identifier set. Feature order may differ because the workflow reorders counts by feature ID before aggregation.

Mitochondrial percentage uses feature IDs beginning with `MT-`, or the first available `adata.var` column among `gene_symbols`, `gene_symbol`, `symbol`, and `gene_name`. Blank symbol entries fall back to their feature IDs. The selected source is recorded in `sample_qc.csv`; if no mitochondrial genes can be identified, the metric is empty rather than reported as zero.

```text
+------------+--------------------------------------+------------------------------------------+
| Field      | Meaning                              | Constraint                               |
+------------+--------------------------------------+------------------------------------------+
| sample_id  | Identifier for one input sample     | Unique in the sample sheet               |
| donor_id   | Biological replicate identifier     | May recur across samples or conditions   |
| condition  | Group used for comparisons           | Required, non-empty text                 |
| batch      | Technical batch or site label       | Required, non-empty text                 |
| input      | H5AD file name                      | Unique .h5ad file beside the sample sheet|
+------------+--------------------------------------+------------------------------------------+
```

Additional columns are accepted but are not used in v0.1. Sample-level `donor_id`, `condition`, and `batch` values from the sample sheet are authoritative.

For each sample and cell type, groups below `--min_cells_per_sample` are excluded from aggregation. Counts from the remaining samples are summed by donor, condition, and cell type. A cell type is retained only when every condition has at least `--min_donors_per_condition` distinct donors. If a cell type fails that gate, it is omitted from the count matrix and marked in `pseudobulk_qc.csv`.

Differential expression uses PyDESeq2, a Python implementation of the DESeq2 method for bulk RNA-seq count comparisons. The tool fits a negative-binomial model to each cell type's donor-level raw counts, then reports log2 fold change (the direction and size of the condition difference), p-value, and Benjamini-Hochberg adjusted p-value (a multiple-testing correction). A paired experiment uses `~ donor_id + condition`. Independent samples use `~ condition`, or `~ batch + condition` when each donor has a single recorded batch. A donor aggregated from multiple batches cannot be batch-adjusted in v0.1 and fails clearly.

Before fitting, the workflow builds the design matrix, a numeric encoding of donor, batch, and condition terms. It checks that the matrix has full column rank and leaves residual degrees of freedom. These checks detect designs where the requested condition effect cannot be distinguished from another term. The batch-by-condition table is a complementary sample-count summary. A cell type with insufficient donors or a non-estimable model is recorded and skipped while other cell types continue.

### Import annotated 10x Matrix Market directories

For 10x Cell Ranger outputs containing `matrix.mtx`, `features.tsv`, and `barcodes.tsv` (plain or gzip), prepare a CSV with these columns:

```csv
sample_id,donor_id,condition,batch,input,annotations
sample_001,donor_001,control,batch_a,control_001/filtered_feature_bc_matrix,control_labels.csv
```

Each annotation CSV must contain `barcode,cell_type` with one label per barcode in the matching matrix. The importer joins labels by barcode, keeps only `Gene Expression` features, and copies the sparse integer counts to `layers['counts']`. Paths are relative to the import CSV or absolute.

```bash
uv run --frozen python -m scripts.prepare_10x --manifest samples_10x.csv --outdir datasets/imported_10x
nextflow run main.nf --samplesheet datasets/imported_10x/samplesheet.csv --outdir results/imported-10x
```

For samples awaiting annotation, add `--allow-unlabeled` and leave their `annotations` fields blank or omit the column. The output preserves the count layer, barcodes and feature IDs for cell filtering, clustering and annotation. Apply reviewed labels before running pseudo-bulk analysis.

### Convert an annotated Seurat RDS sample

If the source is a Seurat RDS (an R file containing the saved single-cell object), run the exporter with R and SeuratObject 5.0.1 or later:

```sh
Rscript scripts/export_seurat_10x.R donor001.rds imported/donor001 RNA reviewed_cell_type
```

Export one RDS per sample. The optional assay and label column default to `RNA` and `cell_type`. The exporter takes the raw `counts` layer, checks that each value is a nonnegative 32-bit integer, writes the stored feature IDs and barcodes, and matches labels by barcode. If a Seurat v5 assay contains separate `counts.*` layers, review and join them in Seurat before export.

In the 10x import manifest, point `input` to the exported directory and `annotations` to its `annotations.csv`. Supply the sample, donor, condition and batch fields, then run `scripts.prepare_10x` as above to produce the H5AD cohort.

Choose a new import output directory for each cohort. The importer publishes it only after all samples pass validation.

### Filter cells and audit retention

For an annotated H5AD cohort, optionally filter out cells before running Nextflow:

```bash
uv run --frozen python -m scripts.filter_cells \
  --samplesheet datasets/imported_10x/samplesheet.csv --outdir datasets/filtered
nextflow run main.nf --samplesheet datasets/filtered/samplesheet.csv --outdir results/filtered
```

The filter always removes zero-count cells. Within each sample it flags low log-transformed total counts, low log-transformed detected-gene counts, and high mitochondrial percentage using the median and a configurable multiple of the median absolute deviation (MAD). A zero or unavailable MAD leaves that metric's filter disabled. `cell_qc.csv` records each barcode's decision, and `cell_qc_summary.csv` records thresholds, mitochondrial percentage, and retention. A sample below `--min-retention` is flagged for review. Samples with zero remaining cells stay in the sample sheet and contribute no counts. Retained cells keep their original count values.

To calculate the three per-cell metrics on an NVIDIA GPU, use `uv run --frozen --extra gpu python -m scripts.filter_cells` with `--qc-backend cuda`.

Enable Scrublet with the expected doublet rate for the input libraries. The example uses 6% as an illustration. Set the rate from the experiment's loading information and run on one capture library per sample-sheet row.

```bash
uv run --locked --extra doublets python -m scripts.filter_cells \
  --samplesheet datasets/imported_10x/samplesheet.csv --outdir datasets/filtered-doublets \
  --expected-doublet-rate 0.06
```

Scrublet scores cells that passed the initial filters. The audit records each score and call, and predicted doublets carry the exclusion reason `PREDICTED_DOUBLET`. The summary records the threshold, number scored, and predicted doublet fraction among scored cells. Samples with at most 30 eligible cells are marked `TOO_FEW_CELLS`. If automatic threshold selection fails, scores are retained, calls are blank, and the sample is marked `THRESHOLD_UNAVAILABLE`. An explicit `--doublet-threshold` overrides the automatic threshold. Scrublet runs on the CPU. To combine it with GPU quality-control metrics, pass both `--extra doublets` and `--extra gpu` to `uv run`, and `--qc-backend cuda` to the filter.

### Check batch and condition before integration

```bash
uv run --frozen python -m scripts.audit_batch_design \
  --samplesheet datasets/filtered/samplesheet.csv --outdir results/batch-audit \
  --require-identifiable
```

The command writes sample and distinct donor counts for each batch and condition, including empty combinations. It checks whether a sample-level model can distinguish condition from batch. With `--require-identifiable`, it writes the audit before exiting unsuccessfully for confounding, unreported batches, or a single batch or condition. Per-cell-type donor designs still require their own checks before differential expression.

Run Harmony to adjust the PCA coordinates for batch and generate UMAP coordinates before and after integration:

```bash
uv run --locked --extra integration python -m scripts.integrate_cells \
  --samplesheet datasets/filtered/samplesheet.csv --outdir results/harmony
```

The integration command audits only the samples with cells in the analysis. If the design fails, the output directory contains the audit and no integration result. On success, `integration/integrated.h5ad` contains the baseline and Harmony embeddings and the original integer count layer. Use those counts for donor-level differential expression. Choose a new output directory for each run.

To compare with scVI (single-cell variational inference, a model that learns compact cell coordinates from counts), use the `scvi` extra and request a training budget:

```sh
uv run --locked --extra scvi python -m scripts.integrate_cells \
  --samplesheet cohort/samplesheet.csv --outdir results/integration-scvi \
  --scvi-epochs 50
```

scVI trains on CPU using the same selected genes as PCA, the original integer counts, and the audited batch column. The H5AD adds `obsm['X_scvi']` and `obsm['X_umap_scvi']`. The run summary records the training budget, seed, device and package versions. The epoch count is the number of training passes requested and should be checked on each cohort.

Score all three embeddings on the same cells with scIB (single-cell integration benchmarking):

```sh
uv run --locked --extra scib python -m scripts.compare_integration \
  --input-h5ad results/integration-scvi/integration/integrated.h5ad \
  --outdir results/integration-comparison
```

`scib_scores.csv` reports three scores. Batch silhouette measures how closely cells from different batches mix within each reference cell type. Integration local inverse Simpson index (iLISI) measures batch diversity among up to 30 nearest cells. Label silhouette measures how clearly the supplied cell types separate. Higher values are better for all three scores. Use `--label-key` to specify a reviewed reference label column. Each reference type needs representation in at least two batches. `label_batch_counts.csv` shows that coverage, and `umap_comparison.png` shows the same cells colored by batch and by label. The scores use the full embeddings, and the silhouette calculations use pairwise distances, so scoring time grows quadratically with cell count.

### Cluster a filtered cohort

```bash
uv run --locked --extra cluster python -m scripts.cluster_cells \
  --samplesheet datasets/filtered/samplesheet.csv --outdir results/cluster-cpu
```

The Scanpy baseline normalizes library sizes to 10,000, applies `log1p`, selects highly variable genes, computes principal components (PCA), and clusters an exact Euclidean neighbor graph with Leiden. The output includes `clustered.h5ad` with unmodified integer counts in `layers['counts']`, `clusters.csv` with sample IDs and barcodes, and `cluster_summary.json` with settings, elapsed analysis time and optional agreement with existing labels. Labels are used only for evaluation.

The experimental `--backend gpu` runs these stages with RAPIDS-SingleCell 0.18.1. Use a separate Python 3.12 environment with the project's dependencies, `scanpy[leiden]==1.12.6`, and `rapids-singlecell[rapids-cu12]==0.18.1` from PyPI and the NVIDIA package index. Building for an RTX 5090 requires an NVCC compiler with `sm_120` support, such as CUDA 12.8. Point `CUDACXX` to the matching compiler before installation. Run `python -m scripts.cluster_cells` from that environment with `--backend gpu`. The two Leiden implementations can yield different partitions even with the same settings and seed.

### Predict cell types with CellTypist

Download `Immune_All_Low.pkl` from the [CellTypist v2 model release](https://celltypist.cog.sanger.ac.uk/models/Pan_Immune_CellTypist/v2/Immune_All_Low.pkl). Use only a trusted model file and its expected SHA-256. The example uses the immune model tested on Kang 2018.

```bash
uv run --locked --extra annotation python -m scripts.annotate_cells \
  --input-h5ad results/cluster-cpu/clustered.h5ad --outdir results/annotation \
  --model /path/to/Immune_All_Low.pkl \
  --model-sha256 290874d35dac039d4c9218c343fde4aac1077709b72a331ce7266f6828c36502 \
  --gene-symbol-column gene_symbols --min-score 0.5
```

Omit `--gene-symbol-column` when the feature IDs are already gene symbols. The command uses the full raw count layer to prepare a temporary normalized matrix. It preserves the input labels and writes predictions and scores separately in `annotated.h5ad` and `annotations.csv`. `annotation_summary.json` records model identity and feature overlap. If reference labels exist, `reference_vs_prediction.csv` reports their overlap with predicted labels. Different label granularity can make exact-name comparisons misleading. Treat scores below the chosen threshold as review flags and check predictions before promoting them to the `cell_type` labels used by differential expression.

Generate confidence distributions and marker dot plots from the annotation output. Choose a marker panel appropriate for the tissue and expected labels.

```bash
uv run --locked --extra annotation python -m scripts.review_annotation \
  --input-h5ad results/annotation/annotated.h5ad --outdir results/annotation-review \
  --gene-symbol-column gene_symbols --markers CD3D CD8A NKG7 FCGR3A LST1 CD14
```

Dot area shows the fraction of cells with a nonzero count and color shows mean log-transformed expression. Normalization uses each cell's total counts across all genes. The stratified CSV breaks down the same metrics by reference and predicted label, donor, and condition when available. The plots and tables support manual review and leave both reference and predicted labels intact.

### Apply reviewed cell types

Prepare a CSV with `sample_id,barcode,reviewed_cell_type`. Use the sample IDs and barcodes in the annotation export, and fill `reviewed_cell_type` from the completed review. Include one row for every cell in the filtered sample sheet. The same barcode can occur in different samples.

```bash
uv run --frozen python -m scripts.apply_reviewed_labels \
  --samplesheet datasets/filtered/samplesheet.csv --labels reviewed_labels.csv \
  --outdir datasets/reviewed
nextflow run main.nf --samplesheet datasets/reviewed/samplesheet.csv \
  --outdir results/reviewed
```

The command writes a new set of H5AD files with the reviewed `cell_type` column. Original counts and feature IDs are preserved. `reviewed_label_audit.csv` records previous and reviewed labels, and `reviewed_label_summary.json` records coverage and the SHA-256 of the review CSV. Duplicate, missing, or unknown cell identifiers stop publication of the cohort.

## Run locally

The workflow was tested with Python 3.12, `uv` (a Python environment and dependency manager), and Nextflow 26.10.7 (the workflow runner). The exact Nextflow version is enforced in `nextflow.config`. Install these tools using the [official uv instructions](https://docs.astral.sh/uv/getting-started/installation/) and [official Nextflow instructions](https://www.nextflow.io/docs/latest/install.html), then run these commands from the repository root in Windows Subsystem for Linux 2 (WSL2) or Linux.

```bash
uv sync --frozen
uv run --frozen ruff check scripts tests
uv run --frozen pytest
nextflow run main.nf -profile test -with-trace results/test-trace.txt
```

The test profile uses 5,000 synthetic cells across six samples, two cell types, and three donors per condition. It writes outputs into `results/` and Nextflow work files into `work/`. Add `-with-timeline results/test-timeline.html` for a visual execution timeline. To regenerate the public inputs, run `uv run --frozen python -m tests.make_test_fixture --outdir assets/test`.

Add `--cluster` to run preprocessing and clustering on the same cohort as the
pseudo-bulk analysis. The tasks read the same inputs independently. Clustering
uses `layers["counts"]` and publishes Leiden labels and two-dimensional UMAP
coordinates under `clustering/`. Pseudo-bulk analysis uses the existing
`obs["cell_type"]` assignments.

```bash
nextflow run main.nf -profile test,cpu --cluster --outdir results/test-cluster-cpu \
  --reference_condition control --test_condition disease
nextflow run main.nf -profile test,gpu --cluster --outdir results/test-cluster-gpu \
  --cluster_python /path/to/rapids-environment/bin/python \
  --reference_condition control --test_condition disease
```

The CPU task uses the locked Scanpy environment. For the GPU task, point
`--cluster_python` to the RAPIDS environment described under preprocessing.
For a real cohort, omit `test` and point `--samplesheet` at the filtered cohort.
The test profile uses two principal components for its four genes.
Use `--cluster_n_genes`, `--cluster_n_pcs`, `--cluster_n_neighbors` and
`--cluster_seed` to set the analysis parameters. Clustering in Nextflow uses
the native profiles. The packaged CPU profiles cover pseudo-bulk analysis.

To run another cohort, keep the sample sheet and its H5AD files together and pass the sheet path.

```bash
nextflow run main.nf \
  --samplesheet /path/to/cohort/samplesheet.csv \
  --outdir results/cohort-01 \
  --raw_layer counts \
  --min_cells_per_sample 20 \
  --min_donors_per_condition 3 \
  -with-trace results/cohort-01/task-trace.txt
```

For a paired or independent two-condition comparison, add the reference and test condition names.

```bash
nextflow run main.nf \
  --samplesheet /path/to/cohort/samplesheet.csv \
  --outdir results/condition-comparison \
  --reference_condition Control \
  --test_condition Disease \
  --min_cells_per_sample 20 \
  --min_donors_per_condition 3 \
  -with-trace results/condition-comparison/task-trace.txt
```

The Python dependency lock is stored in `uv.lock`. The Nextflow manifest pins the runner to version 26.10.7.

### Run from a parameter file

The [example parameter file](assets/test/params.json) lists the sample sheet, output directory, comparison groups, count layer and quality thresholds in one place. From the repository root, run:

```bash
nextflow run main.nf -params-file assets/test/params.json
```

For a new cohort, copy the file and edit the sample sheet and output paths first. The reference and test values must match the `condition` column. Remove both values for a counts-only run. Relative paths start at the directory where you launch Nextflow. Choose the execution profile separately, such as `-profile docker` for the local CPU container.

## Run quality-control calculations on an NVIDIA GPU

The optional `gpu` profile computes per-cell total counts, detected gene counts, and mitochondrial counts on a CUDA device. It records the backend, GPU model, and CuPy version in `run_summary.json`. Sample filtering, donor aggregation, PyDESeq2, and report generation run on the CPU.

```bash
uv sync --locked --extra gpu
nextflow run main.nf -profile test,gpu --outdir results/gpu-test
```

The GPU profile requires a CUDA-capable NVIDIA driver. It exits with an error if CUDA cannot initialize.

## Run the analysis in a CPU container

Build the image from the repository root and enable the `docker` Nextflow profile. Nextflow stages the inputs and starts the analysis with Python from the image. The host needs Nextflow and a working Docker daemon.

```bash
docker build --tag nf-sc-pseudobulk:local .
nextflow run main.nf -profile test,docker \
  --reference_condition control --test_condition disease \
  --outdir results/docker-nextflow
```

For a supplied cohort, use `-profile docker` with `--samplesheet`. The image uses CPU quality control. Use the native `gpu` profile for CUDA quality control.

You can also run the Python analysis and report directly. These commands mount the synthetic inputs read-only and write the results to a separate directory.

```bash
mkdir -p results/docker-demo
docker run --rm \
  --mount "type=bind,source=$PWD/assets/test,target=/inputs,readonly" \
  --mount "type=bind,source=$PWD/results/docker-demo,target=/output" \
  nf-sc-pseudobulk:local python -m scripts.pseudobulk \
  --samplesheet /inputs/samplesheet.csv --input-dir /inputs \
  --reference-condition control --test-condition disease --outdir /output
docker run --rm \
  --mount "type=bind,source=$PWD/results/docker-demo,target=/output" \
  nf-sc-pseudobulk:local python -m scripts.report --results-dir /output
```

The container commands run the Python analysis and report directly. Open `results/docker-demo/report.html` beside the generated tables.

## Configure Slurm/Apptainer or AWS Batch

Both profiles run the CPU analysis with the dependencies from the supplied image. The workflow checkout, inputs, and work directory must be accessible to the selected executor.

For Slurm, run Nextflow from a submission node with `sbatch` and Apptainer available. Place the Nextflow work directory and any image files on a shared filesystem. In `slurm-site.config`, supply a SIF file (Apptainer's image format) or a registry image pinned to a digest. The scheduler uses its default partition if you omit `process.queue`. [Nextflow Slurm executor](https://docs.seqera.io/nextflow/executor#slurm).

```groovy
process.container = 'file:///shared/containers/nf-sc-pseudobulk.sif'
process.queue = 'compute'
```

```bash
nextflow -c slurm-site.config run main.nf -profile test,slurm,apptainer \
  -work-dir /shared/project/work \
  --outdir /shared/project/slurm-results \
  --reference_condition control --test_condition disease
```

For AWS Batch, supply an existing EC2 job queue, an image that the compute environment can pull, and an S3 work directory. The launcher and jobs use their configured AWS credentials or roles. Set the following in `batch-site.config`. For the standard AWS CLI staging setup, set `aws.batch.cliPath` to a self-contained AWS CLI installation on the EC2 compute machines. [Nextflow AWS Batch setup](https://docs.seqera.io/nextflow/aws).

```groovy
process.container = '<registry>/nf-sc-pseudobulk@sha256:<digest>'
process.queue = '<queue>'
aws.region = '<region>'
```

```bash
nextflow -c batch-site.config run main.nf -profile test,awsbatch \
  -work-dir 's3://<bucket>/nextflow/work' --outdir 's3://<bucket>/nextflow/results' \
  --reference_condition control --test_condition disease
```

For a supplied cohort, remove `test` and set `--samplesheet`. Keep the H5AD input objects alongside the sample sheet. The Docker profile has been executed end to end. Slurm/Apptainer and AWS Batch configuration checks run locally, and execution acceptance requires the target environments.

## Generate a result report

To include upstream checks on the report's first screen, place `cell_qc_summary.csv` and `cell_qc.csv` from cell filtering alongside the Nextflow outputs. Add `batch_design.json` and `batch_design_counts.csv` from the corresponding batch audit. Render the report after copying those files. The page surfaces flagged samples and batch audit findings next to their source links.

Generate a PDF with one threshold figure per sample, then link it from the offline report:

```bash
uv run --frozen python -m scripts.plot_cell_qc --results-dir results/report-demo
uv run --frozen python -m scripts.report --results-dir results/report-demo
```

The plots use the recorded thresholds and retention decisions. Total counts and detected genes use the same log transform as the filter. A panel with no measurements or no recorded threshold labels that state explicitly.

Run a synthetic comparison and generate the HTML report from its output directory.

```bash
nextflow run main.nf -profile test \
  --reference_condition control --test_condition disease \
  --outdir results/report-demo
uv run --frozen python -m scripts.report --results-dir results/report-demo
```

Open `results/report-demo/report.html` in a browser. The report shows which cell types were analyzed or skipped, why they were skipped, which donor counts entered the model, and a preview of the gene results. The `control` and `disease` labels in this demo refer to simulated groups. For a count-only run, the report shows the retained donor counts and the quality-control decisions.

Use the same report command with any completed workflow output directory. Keep `report.html` alongside the original result files so its relative links work when the directory is moved. The page works offline, and the result files linked from it include donor and sample identifiers.

## Outputs

Matrix Market is a text-based sparse matrix format. Its row order is recorded in `pseudobulk_features.tsv`, and its column order is recorded in `pseudobulk_samples.tsv`.

```text
+-------------------------+--------------------------------------------------------------+
| File                    | Contents                                                     |
+-------------------------+--------------------------------------------------------------+
| pseudobulk_counts.mtx   | Integer count matrix with genes as rows and samples as columns |
| pseudobulk_features.tsv | Feature IDs in matrix row order                              |
| pseudobulk_samples.tsv  | Donor and condition labels in matrix column order             |
| sample_qc.csv           | Per-sample and per-cell-type QC metrics                       |
| pseudobulk_qc.csv       | Donor-level cell counts and donor-threshold decisions         |
| batch_condition.csv     | Sample counts per condition and batch combination             |
| run_summary.json        | Run status, thresholds, dimensions, and package versions      |
| differential_expression.csv | Per-gene effects and adjusted p-values, grouped by cell type |
| differential_expression_designs.csv | Per-cell-type model and skip decisions             |
| differential_expression_summary.json | Requested contrast and model status             |
| nextflow_trace.txt      | Per-task state and elapsed time when tracing is enabled       |
+-------------------------+--------------------------------------------------------------+
```

## Current scope and next development target

For each cell type, paired samples use the design `~ donor_id + condition`. Independent samples use `~ condition`, or `~ batch + condition` when a real batch label is available. The workflow checks design-matrix rank and residual degrees of freedom before fitting PyDESeq2. Adjusted p-values are corrected within each cell type, not across all cell types together.

The differential expression workflow reads reviewed cell type labels from `obs['cell_type']`. Separate commands support clustering, batch integration, CellTypist predictions and interpretation of fitted contrasts. The Slurm/Apptainer and AWS Batch profiles have local configuration checks and still need execution on their target infrastructure.

The real paired-donor example is documented in [001_kang2018_reproduction.md](docs/001_kang2018_reproduction.md). That example validates paired stimulation analysis. Its source has no batch field, so it does not validate multi-center batch correction.

## Interpret fitted contrasts with pathway enrichment

Use preranked gene set enrichment analysis (GSEA) to ask whether genes in a pathway tend to move together. The input is the signed Wald statistic from each fitted cell type. Its sign follows the test condition relative to the reference, and its magnitude reflects the effect relative to its uncertainty. Use gene sets written with the same identifiers as `gene_id`.

For the human gene symbols in the Kang example, download and extract the [Reactome 98 GMT archive](https://reactome.org/download/98/ReactomePathways.gmt.zip), then run:

```bash
uv run --locked --extra pathways python -m scripts.enrich_pathways \
  --differential-expression results/kang/differential_expression.csv \
  --gmt ReactomePathways.gmt --library-version 'Reactome 98' \
  --gmt-sha256 a9feaa3ae9bbb746422cba77a669813de627fb15b7d7478b67c8d57020ec26ae \
  --outdir results/kang-pathways
```

`pathway_enrichment.csv` reports the direction, matched-gene count, permutation p-value, GSEA false discovery rate (FDR) and the genes driving the enrichment. The FDR applies within each cell type. A zero p-value means that the sampled permutations produced no result as extreme as the observed score. `pathway_summary.json` records both input hashes, the release, random seed and cell types excluded for lack of variation or gene overlap. [GSEApy prerank documentation](https://gseapy.readthedocs.io/en/latest/run.html#gseapy.prerank).

### Infer transcription factor activity

The signed network associates each regulator with genes that it activates or represses. Decoupler fits a univariate linear model (ULM) relating those signed weights to the Wald statistics of the fitted contrast. A positive activity score means the expression changes agree with the network's predicted direction in the test condition.

For human gene symbols, use the [CollecTRI 2.0 network](https://zenodo.org/records/8192729) and its `CollecTRI_regulons.csv` file:

```bash
uv run --locked --extra tf python -m scripts.infer_tf_activity \
  --differential-expression results/kang/differential_expression.csv \
  --network CollecTRI_regulons.csv --network-version 'CollecTRI 2.0 (Zenodo 8192729)' \
  --network-sha256 4473c9189dd53dacc80297709ad1452dda1086a1cc2185f9a56146c261668701 \
  --outdir results/kang-tf
```

`tf_activity.csv` includes the score, matched target count, two-sided p-value and Benjamini-Hochberg adjusted p-value for each cell type and regulator. The p-values use double precision to preserve small probabilities. Interpret the scores as evidence from the target genes. For example, a positive STAT1 score can support a response even when STAT1's own RNA abundance changes little. `tf_activity_summary.json` records the data and network hashes, target threshold and cell-type eligibility. [Decoupler ULM documentation](https://decoupler.readthedocs.io/en/latest/api/generated/decoupler.mt.ulm.html).

## Build the scientific report

Install [Quarto](https://quarto.org/docs/get-started/). Version 1.11.9 is used in the report test. Run this command with the completed analysis outputs and optional interpretation folders:

```bash
uv run --frozen python -m scripts.scientific_report \
  --results-dir results/kang --pathways-dir results/kang-pathways \
  --tf-dir results/kang-tf --trace results/kang/nextflow_trace.tsv \
  --outdir results/kang-scientific-report
```

Open `report.html` and keep it with its `sources/` directory when sharing offline. The report includes prioritized findings, quality checks, donor-weighted cell composition, model decisions, software versions, and execution metrics when a task trace is supplied. Use `--study-context` for a short, reviewed explanation of the comparison. The report verifies that the optional interpretation summaries name the same differential-expression input by SHA-256 and lists the hashes of bundled evidence. Put matching filter and batch audit outputs beside the analysis results to include their warnings and threshold plots.

### Export the Excel result tables

Generate the workbook from the scientific report bundle so the gene, pathway and transcription factor tables use the same analysis. Download the human-gene [HGNC complete-set TSV](https://www.genenames.org/download/), retain that copy, and record its SHA-256 before exporting:

```bash
uv run --locked --extra excel python -m scripts.export_workbook \
  --report-dir results/kang-scientific-report \
  --hgnc hgnc_complete_set.txt --hgnc-sha256 '<verified SHA-256>' \
  --output results/kang-expression.xlsx
```

Each fitted cell type has its own worksheet with gene identifiers, effect estimates and p-values. The workbook appends approved HGNC gene names, families and locus types when the input gene ID exactly matches a human symbol. Genes without a match keep their original ID and blank annotation fields. The pathway and activity tabs appear when the source tables are included in the report. The `Read me` sheet lists the contrast, matching coverage and source checksums.

### Export differential-expression and pathway figures

```bash
uv run --frozen python -m scripts.plot_expression \
  --report-dir results/kang-scientific-report --outdir results/kang-figures
```

The command verifies the report's source hashes and writes vector PDF and SVG figures. Volcano plots show the log2 fold change and the within-cell-type adjusted p-value. The defaults highlight genes at adjusted p ≤ 0.05 and absolute log2 fold change ≥ 1. Zero and very small p-values are displayed at a maximum height of 300 on the negative log scale. Pathway lollipop plots show signed normalized enrichment scores for up to ten pathways per cell type, ordered by false discovery rate q-value and then by absolute score. A filled circle indicates q ≤ 0.05. The thresholds are display settings. The manifest records the source hashes, settings and file names.

### Assemble a processed H5AD

Run CellTypist on the integrated H5AD from the scVI-enabled integration, using a cohort with reviewed cell labels in `obs["cell_type"]`. Supply the cell QC outputs and the pseudo-bulk analysis of that same retained, reviewed cohort:

```bash
uv run --frozen python -m scripts.assemble_processed \
  --annotated-dir results/annotation --qc-dir results/filtered \
  --analysis-dir results/pseudobulk --outdir results/processed
```

The export matches retained cells by sample and barcode, verifies recorded cell totals against raw counts and recomputes each published pseudo-bulk column. In `processed.h5ad`, original counts stay in `layers["counts"]`, scVI coordinates in `obsm["X_scvi"]`, and cell labels, prediction confidence and QC fields in `obs`. In `uns["pseudobulk"]`, use `feature_ids` and `columns.index` for the two axes of the sparse `counts` matrix. Keep `processed_manifest.json` with the object. It records the source and output hashes and the analysis settings.

## Data and license

Only synthetic or redistributable fixtures belong under `assets/test/`. Client data and private outputs must remain outside version control.

The software is available under the [MIT License](LICENSE). Third-party datasets are subject to their own reuse terms.

## References

- Nextflow configuration and profiles: https://www.nextflow.io/docs/latest/config.html
- AnnData file format and API: https://anndata.readthedocs.io/en/latest/
- Single-cell pseudo-bulk best practices: https://www.sc-best-practices.org/conditions/differential_gene_expression.html
