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

process CLUSTER_CELLS {
    tag 'sample-cohort'
    cpus 2

    publishDir params.outdir, mode: 'copy'

    input:
    path samplesheet, stageAs: 'cohort/samplesheet.csv'
    path h5ad_files, stageAs: 'cohort/*'
    path analysis_scripts, stageAs: 'scripts/*'
    path dependency_files, stageAs: 'dependencies/*'
    val backend
    val gpu_python
    val n_genes
    val n_pcs
    val n_neighbors
    val seed

    output:
    path 'clustering'

    script:
    if (task.ext.use_image_python) {
        error 'Use the native cpu or gpu profile for clustering.'
    }
    if (backend == 'gpu' && !gpu_python) {
        error 'Set --cluster_python to the Python executable in your RAPIDS environment.'
    }
    def python = backend == 'gpu'
        ? quoteShellArgument(gpu_python)
        : "uv run --project ${quoteShellArgument(projectDir)} --frozen --extra cluster python"
    """
    export OMP_NUM_THREADS=${task.cpus} OPENBLAS_NUM_THREADS=${task.cpus}
    export MKL_NUM_THREADS=${task.cpus} NUMBA_NUM_THREADS=${task.cpus}
    ${python} -m scripts.cluster_cells \\
        --samplesheet cohort/samplesheet.csv \\
        --outdir clustering \\
        --backend ${quoteShellArgument(backend)} \\
        --n-genes ${n_genes} --n-pcs ${n_pcs} --n-neighbors ${n_neighbors} --seed ${seed} --umap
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

    def source_scripts = [
        file("${projectDir}/scripts/__init__.py"),
        file("${projectDir}/scripts/pseudobulk.py"),
        file("${projectDir}/scripts/differential_expression.py"),
        file("${projectDir}/scripts/gpu_qc.py")
    ]
    def dependencies = Channel.value([
        file("${projectDir}/pyproject.toml"), file("${projectDir}/uv.lock")
    ])
    if (params.cluster) {
        CLUSTER_CELLS(
            Channel.value(samplesheet_path),
            input_files,
            Channel.value(source_scripts + [file("${projectDir}/scripts/cluster_cells.py")]),
            dependencies,
            Channel.value(params.cluster_backend.toString()),
            Channel.value(params.cluster_python ?: ''),
            Channel.value(params.cluster_n_genes as Integer),
            Channel.value(params.cluster_n_pcs as Integer),
            Channel.value(params.cluster_n_neighbors as Integer),
            Channel.value(params.cluster_seed as Integer)
        )
    }
    ANALYZE_PSEUDOBULK(
        Channel.value(samplesheet_path),
        input_files,
        Channel.value(source_scripts),
        dependencies,
        Channel.value(quoteShellArgument(params.raw_layer)),
        Channel.value(params.min_cells_per_sample as Integer),
        Channel.value(params.min_donors_per_condition as Integer),
        Channel.value(quoteShellArgument(params.reference_condition ?: '')),
        Channel.value(quoteShellArgument(params.test_condition ?: '')),
        Channel.value(params.qc_backend.toString())
    )
}
