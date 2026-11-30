nextflow.enable.dsl = 2

process ANALYZE_PSEUDOBULK {
    tag 'sample-cohort'

    publishDir params.outdir, mode: 'copy'

    input:
    path samplesheet, stageAs: 'cohort.csv'
    path h5ad_files, stageAs: 'inputs/*'
    path analysis_script, stageAs: 'pseudobulk.py'
    path dependency_files, stageAs: 'dependencies/*'
    val raw_layer
    val min_cells_per_sample
    val min_donors_per_condition

    output:
    path 'sample_qc.csv'
    path 'pseudobulk_qc.csv'
    path 'batch_condition.csv'
    path 'pseudobulk_counts.mtx'
    path 'pseudobulk_features.tsv'
    path 'pseudobulk_samples.tsv'
    path 'run_summary.json'

    script:
    """
    uv run --project '${projectDir}' --frozen python pseudobulk.py \\
        --samplesheet cohort.csv \\
        --input-dir inputs \\
        --raw-layer '${raw_layer}' \\
        --min-cells-per-sample ${min_cells_per_sample} \\
        --min-donors-per-condition ${min_donors_per_condition} \\
        --outdir .
    """
}

workflow {
    if (!params.samplesheet) {
        error 'Set --samplesheet or run with -profile test.'
    }

    def samplesheet_path = file(params.samplesheet).toAbsolutePath()
    if (!samplesheet_path.isFile()) {
        error "Sample sheet is not a file: ${params.samplesheet}"
    }

    def input_files = Channel
        .fromPath(samplesheet_path)
        .splitCsv(header: true)
        .map { row ->
            def input_name = row.input?.trim()
            def is_sibling_h5ad = input_name &&
                !input_name.contains('/') &&
                !input_name.contains('\\') &&
                input_name.toLowerCase(Locale.ROOT).endsWith('.h5ad')
            def input_path = is_sibling_h5ad
                ? samplesheet_path.parent.resolve(input_name).normalize()
                : samplesheet_path
            input_path.isFile() ? input_path : samplesheet_path
        }
        .toList()

    ANALYZE_PSEUDOBULK(
        Channel.value(samplesheet_path),
        input_files,
        Channel.value(file("${projectDir}/scripts/pseudobulk.py")),
        Channel.value([file("${projectDir}/pyproject.toml"), file("${projectDir}/uv.lock")]),
        Channel.value(params.raw_layer.toString()),
        Channel.value(params.min_cells_per_sample as Integer),
        Channel.value(params.min_donors_per_condition as Integer)
    )
}
