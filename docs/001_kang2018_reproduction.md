# Kang 2018 reproduction case

This case uses the public Kang et al. 2018 PBMC experiment to exercise the real-data path. The experiment contains paired control and interferon-beta stimulated measurements for eight donors. The paired donor is the experimental replicate, so the differential-expression model includes donor identity before the condition contrast.

```text
public Kang 2018 H5AD
        |
        v
validate integer counts + donor/condition completeness
        |
        v
write 16 sample-level H5AD files with layers['counts']
        |
        v
aggregate donor x condition x cell_type
        |
        v
fit ~ donor_id + condition per eligible cell type
```

## Source and provenance

- GEO accession `GSE96583`, “Multiplexing droplet-based single cell RNA-sequencing using genetic barcodes”. GEO reports five original multiplexed samples, SLE patients and controls, and the control versus interferon-beta stimulation design. https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96583
- Kang et al. 2018 reference. https://doi.org/10.1038/nbt.4042
- The annotated H5AD used by the sc-best-practices differential-expression chapter is identified as a Kang 2018 dataset and is available from the public Lamin artifact `theislab/sc-best-practices`, key `conditions/differential_gene_expression.h5ad`. The artifact page reports 124 MB and the source notebook records the same H5AD generation. https://lamin.ai/theislab/sc-best-practices/artifact/osmtqcMMwXHulZL10000
- Zenodo provides an independent processed Kang 2018 object under CC BY 4.0. https://zenodo.org/records/10069528

The exact Lamin H5AD artifact page does not declare its own reuse license. The separate Zenodo record has a CC BY 4.0 license, but that license statement should not be assumed to cover the Lamin artifact. The source H5AD, converted files, and derived result tables are not committed to this repository.

This is a paired stimulation analysis, not a case-versus-control lupus analysis. Donor identity is included in the model. The source artifact has no batch field, so this case does not validate batch correction or a multi-center design. GEO also describes multiplexed libraries from SLE patients and controls, so the response should be interpreted as the within-donor stimulation contrast in this processed cohort.

The source artifact is downloaded with Lamin CLI 1.22.0's public command.

```bash
uvx --from lamin-cli==1.22.0 lamin load \
  https://lamin.ai/theislab/sc-best-practices/artifact/osmtqcMMwXHulZL10000
```

The source file used for the verified run had SHA-256 `229d767ff229cda5b8ec335ead831ef9eee3908bd763055515ce25874428deff`.

## Source checks

The source H5AD contains 24,673 cells and 15,706 genes. Its expression matrix is sparse, non-negative, finite, and integer-valued. Row sums exactly equal `obs['nCount_RNA']`. The required source columns are `replicate`, `label`, `cell_type`, and `nCount_RNA`. The eight donors each have both `ctrl` and `stim` labels.

The converter keeps only `cell_type` in `obs`, copies the original gene symbol column to `var['gene_symbols']`, stores the matrix as `int32`, and writes `layers['counts']`. This removes visualization embeddings and unrelated metadata from the analysis inputs while preserving the information used by this workflow.

```bash
uv run --frozen python -m scripts.prepare_kang2018 \
  --input-h5ad /path/to/differential_gene_expression.h5ad \
  --outdir datasets/kang2018
```

## Analysis command

Run from the repository root. The `ctrl` group is the reference and `stim` is the tested condition. The command requires 20 cells per sample and cell type and three donors per condition.

```bash
nextflow run main.nf \
  --samplesheet datasets/kang2018/samplesheet.csv \
  --outdir results/kang2018 \
  --reference_condition ctrl \
  --test_condition stim \
  --min_cells_per_sample 20 \
  --min_donors_per_condition 3 \
  -with-trace results/kang2018/task-trace.txt
```

The paired design is `~ donor_id + condition`. A cell type with incomplete donor-condition pairs is restricted to complete donors and reports the number excluded in `differential_expression_designs.csv`. A cell type with too few donors is reported and skipped instead of invalidating other cell types.

## Verification

Run the source validator, converter tests, design-model tests, and Nextflow entry-point tests with `uv run --frozen pytest`. Run the real cohort with the command above and review `differential_expression_designs.csv` before interpreting any cell-type result.

The exact Lamin artifact page does not state a reuse license. This repository therefore contains the downloader instructions and deterministic converter, but no source data, converted cohort, or derived result tables. The numerical outputs remain local until the artifact reuse terms are confirmed.

## Reproducibility boundary

The dataset, converted H5AD files, Nextflow work directory, and result tables are local experiment artifacts. The repository stores the converter and this reproduction contract, not the 249 MB converted cohort or its generated output.
