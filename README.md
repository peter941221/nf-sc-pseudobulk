# nf-sc-pseudobulk

A reproducible Nextflow workflow for preparing pseudo-bulk counts from annotated single-cell RNA sequencing (scRNA-seq) samples. Pseudo-bulk means adding the raw gene counts from cells that belong to the same biological donor, condition, and cell type. The donor remains the statistical replicate, so a donor with many cells does not count as many independent samples.

Version 0.1 implements input validation, per-sample and per-cell-type quality control (QC) summaries, sample-level cell-count gates, donor-level aggregation, and a batch-by-condition count table. It does not yet perform normalization (adjusting counts for library size), integration (aligning samples while accounting for technical variation), cell annotation (assigning biological cell labels), differential-expression testing (testing gene-count differences between conditions), or pathway analysis (grouping results by biological pathways).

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
 Matrix Market counts + metadata + QC and run summary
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

The batch-by-condition table is a screening summary. It does not establish that a particular statistical model is identifiable, which means the data cannot yet prove that batch and condition effects can be separated. Differential-expression model fitting and design-matrix checks are outside the current implementation.

## Run locally

The workflow was tested with Python 3.12, `uv` (a Python environment and dependency manager), and Nextflow 26.10.7 (the workflow runner). The exact Nextflow version is enforced in `nextflow.config`. Install these tools using the [official uv instructions](https://docs.astral.sh/uv/getting-started/installation/) and [official Nextflow instructions](https://www.nextflow.io/docs/latest/install.html), then run these commands from the repository root in Windows Subsystem for Linux 2 (WSL2) or Linux.

```bash
uv sync --frozen
uv run --frozen ruff check scripts tests
uv run --frozen pytest
nextflow run main.nf -profile test -with-trace results/test-trace.txt
```

The test profile uses six fully synthetic samples, two cell types, and three donors per condition. It writes outputs into `results/` and Nextflow work files into `work/`.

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

The Python dependency lock is stored in `uv.lock`. The Nextflow manifest requires version 26.10.7 or newer.

## Outputs

Matrix Market is a text-based sparse matrix format. Its row order is recorded in `pseudobulk_features.tsv`, and its column order is recorded in `pseudobulk_samples.tsv`.

```text
+-------------------------+--------------------------------------------------------------+
| File                    | Contents                                                     |
+-------------------------+--------------------------------------------------------------+
| pseudobulk_counts.mtx   | Integer count matrix, genes by pseudo-bulk samples           |
| pseudobulk_features.tsv | Feature IDs in matrix row order                              |
| pseudobulk_samples.tsv  | Donor, condition, cell type, samples, batches in column order|
| sample_qc.csv           | Per-sample and per-cell-type counts and summary QC metrics   |
| pseudobulk_qc.csv       | Donor-level cell counts and donor-threshold decisions       |
| batch_condition.csv     | Sample counts per condition and batch combination           |
| run_summary.json        | Run status, thresholds, dimensions, and package versions    |
| nextflow_trace.txt      | Per-task state and elapsed time when tracing is enabled     |
+-------------------------+--------------------------------------------------------------+
```

## Current scope and next development target

Version 0.1 prepares raw count matrices for downstream statistical analysis. It does not run MAD filtering, doublet detection, normalization, CPU/GPU integration, cell type annotation, differential-expression testing, or pathway analysis. Input objects therefore need cell type labels before this workflow can aggregate by cell type.

The next implementation target is a documented differential-expression design with explicit paired-donor handling and estimability checks. GPU, HPC, and cloud execution should follow once the CPU result contract is stable.

## Data and license

Only synthetic or redistributable fixtures belong under `assets/test/`. Client data and private outputs must remain outside version control.

No software license has been selected. Add one before accepting external contributions or granting reuse rights.

## References

- Nextflow configuration and profiles: https://www.nextflow.io/docs/latest/config.html
- AnnData file format and API: https://anndata.readthedocs.io/en/latest/
- Single-cell pseudo-bulk best practices: https://www.sc-best-practices.org/conditions/differential_gene_expression.html
