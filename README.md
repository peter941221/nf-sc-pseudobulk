# nf-sc-pseudobulk

Planned reproducible reference pipeline for multi-sample single-cell RNA-seq (scRNA-seq) integration and donor-level pseudo-bulk differential expression.

This repository is at the bootstrap stage. The production workflow described below is planned and has not yet been implemented.

## Design goal

The pipeline will turn a validated sample sheet and public single-cell inputs into auditable analysis assets.

```text
samplesheet.csv + public input data
                |
                v
        input validation and QC gate
                |
                v
      CPU/GPU preprocessing and clustering
                |
                v
      integration, confounding checks, labels
                |
                v
      donor-level pseudo-bulk statistics
                |
                v
    HTML report + tables + reproducibility metadata
```

Planned execution targets include local development, containerized HPC execution, and cloud execution through Nextflow profiles. CPU and GPU paths will be compared with a fixed benchmark protocol before any performance claim is published.

## Planned safeguards

- Validate file format, gene identifiers, required metadata, and sample-level uniqueness before analysis.
- Treat donor or biological sample as the statistical replicate for pseudo-bulk testing.
- Detect complete or near-complete batch and condition confounding before fitting models.
- Keep raw counts separate from normalized and integrated representations.
- Pin public data releases, software versions, model versions, random seeds, and parameters.
- Ship a small smoke-test fixture that exercises both successful and blocked QC paths.

## Development roadmap

1. Define the input contract and create deterministic public test fixtures.
2. Add a minimal Nextflow DSL2 workflow with a local test profile and machine-readable reports.
3. Implement per-sample QC, doublet flags, and the explicit stop-or-warn policy for failed samples.
4. Add CPU and GPU preprocessing as separate, version-pinned execution paths.
5. Add integration evaluation, donor-level pseudo-bulk testing, and pathway analysis.
6. Render the biological findings brief, technical appendix, tables, checksums, and provenance.
7. Benchmark representative input sizes and publish measured runtime, memory, GPU memory, and cost.

## Data policy

The public repository contains code, configuration, tests, documentation, and small synthetic or redistributable fixtures only. Put public fixtures under `assets/test/` and treat every file there as public. Put private data, reports, and generated analysis outputs under the ignored `data/`, `private-results/`, or `private-reports/` paths.

## License

No license has been selected yet. Add one before accepting external contributions or redistributing the workflow.
