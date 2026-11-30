nextflow.enable.dsl = 2

def quoteShellArgument(value) {
    "'${value.toString().replace("'", "'\"'\"'")}'"
}

process ANALYZE_PSEUDOBULK {
    tag 'sample-cohort'

    publishDir params.outdir, mode: 'copy'

    input:
    path samplesheet, stageAs: 'cohort.csv'
    path h5ad_files, stageAs: 'inputs/*'
    path analysis_scripts, stageAs: 'scripts/*'
    path dependency_files, stageAs: 'dependencies/*'
    val raw_layer_argument
    val min_cells_per_sample
    val min_donors_per_condition
    val reference_condition_argument
    val test_condition_argument
    val qc_backend

    output:
    path 'sample_qc.csv'
    path 'pseudobulk_qc.csv'
    path 'batch_condition.csv'
    path 'pseudobulk_counts.mtx'
    path 'pseudobulk_features.tsv'
    path 'pseudobulk_samples.tsv'
    path 'run_summary.json'
    path 'differential_expression.csv'
    path 'differential_expression_designs.csv'
    path 'differential_expression_summary.json'

    script:
    def uv_extra = qc_backend == 'cuda' ? '--extra gpu' : ''
    if (task.ext.use_image_python && !task.container) {
        error 'Set process.container in the site configuration to use the packaged runtime.'
    }
    if (task.ext.use_image_python && qc_backend != 'cpu') {
        error 'The packaged runtime supports CPU QC. Use the gpu profile with the native runtime for CUDA.'
    }
    def python = task.ext.use_image_python
        ? 'python'
        : "uv run --project ${quoteShellArgument(projectDir)} --frozen ${uv_extra} python"
    """
    ${python} -m scripts.pseudobulk \\
        --samplesheet cohort.csv \\
        --input-dir inputs \\
        --raw-layer=${raw_layer_argument} \\
        --min-cells-per-sample ${min_cells_per_sample} \\
        --min-donors-per-condition ${min_donors_per_condition} \\
        --reference-condition ${reference_condition_argument} \\
        --test-condition ${test_condition_argument} \\
        --qc-backend ${quoteShellArgument(qc_backend)} \\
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
        Channel.value([
            file("${projectDir}/scripts/__init__.py"),
            file("${projectDir}/scripts/pseudobulk.py"),
            file("${projectDir}/scripts/differential_expression.py"),
            file("${projectDir}/scripts/gpu_qc.py")
        ]),
        Channel.value([file("${projectDir}/pyproject.toml"), file("${projectDir}/uv.lock")]),
        Channel.value(quoteShellArgument(params.raw_layer)),
        Channel.value(params.min_cells_per_sample as Integer),
        Channel.value(params.min_donors_per_condition as Integer),
        Channel.value(quoteShellArgument(params.reference_condition ?: '')),
        Channel.value(quoteShellArgument(params.test_condition ?: '')),
        Channel.value(params.qc_backend.toString())
    )
}
