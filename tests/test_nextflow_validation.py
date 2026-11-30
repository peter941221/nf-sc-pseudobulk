from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from anndata import read_h5ad
from scipy.io import mminfo
from scipy.sparse import vstack

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NEXTFLOW = os.environ.get("NEXTFLOW_BIN") or shutil.which("nextflow")
pytestmark = pytest.mark.skipif(NEXTFLOW is None, reason="Nextflow is not installed")


def _write_samplesheet(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "donor_id", "condition", "batch", "input"],
        )
        writer.writeheader()
        writer.writerows(rows)


def _run_nextflow(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    environment = os.environ.copy()
    environment["NXF_ANSI_LOG"] = "false"

    return subprocess.run(
        [
            str(NEXTFLOW),
            "run",
            str(PROJECT_ROOT / "main.nf"),
            "--outdir",
            str(tmp_path / "results"),
            "-work-dir",
            str(tmp_path / "work"),
            *args,
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


def _run_invalid_samplesheet(
    tmp_path: Path, rows: list[dict[str, str]]
) -> subprocess.CompletedProcess[str]:
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(samplesheet, rows)
    return _run_nextflow(tmp_path, "--samplesheet", str(samplesheet))


def _nextflow_config(tmp_path: Path, profiles: str, settings: str) -> dict:
    site_config = tmp_path / "site.config"
    site_config.write_text(settings, encoding="utf-8")
    result = subprocess.run(
        [str(NEXTFLOW), "-c", str(site_config), "config", "-profile", profiles, "-o", "json"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(result.stdout)


def test_slurm_apptainer_uses_site_container_and_partition(tmp_path: Path) -> None:
    image = "file:///shared/containers/nf-sc-pseudobulk.sif"
    config = _nextflow_config(
        tmp_path, "slurm,apptainer", f"process.container = '{image}'\nprocess.queue = 'compute'\n"
    )
    assert config["process"]["executor"] == "slurm"
    assert config["process"]["container"] == image
    assert config["process"]["queue"] == "compute"
    assert config["process"]["ext"]["use_image_python"] is True
    assert config["apptainer"]["enabled"] is True
    assert config["apptainer"]["autoMounts"] is True


@pytest.mark.skipif(
    os.environ.get("NEXTFLOW_TEST_AWS_CONFIG") != "1",
    reason="Set NEXTFLOW_TEST_AWS_CONFIG=1 after installing the nf-amazon plugin",
)
def test_aws_batch_uses_site_container_queue_and_region(tmp_path: Path) -> None:
    image = "registry.example.invalid/pseudobulk@sha256:" + "a" * 64
    config = _nextflow_config(
        tmp_path,
        "awsbatch",
        f"process.container = '{image}'\n"
        "process.queue = 'fixture-queue'\n"
        "aws.region = 'us-east-1'\n"
        "workDir = 's3://fixture-bucket/work'\n",
    )
    assert config["process"]["executor"] == "awsbatch"
    assert config["process"]["container"] == image
    assert config["process"]["queue"] == "fixture-queue"
    assert config["process"]["ext"]["use_image_python"] is True
    assert config["aws"]["region"] == "us-east-1"
    assert config["workDir"] == "s3://fixture-bucket/work"


def test_nextflow_accepts_apostrophe_in_raw_layer(tmp_path: Path, sample_factory) -> None:
    sample_path = sample_factory(tmp_path, "sample_01", "donor_01", "control", "batch_a")
    layer = "donor's counts"
    adata = read_h5ad(sample_path)
    adata.layers[layer] = adata.layers.pop("counts")
    adata.write_h5ad(sample_path)
    samplesheet = tmp_path / "samplesheet.csv"
    _write_samplesheet(
        samplesheet,
        [
            {
                "sample_id": "sample_01",
                "donor_id": "donor_01",
                "condition": "control",
                "batch": "batch_a",
                "input": sample_path.name,
            }
        ],
    )

    result = _run_nextflow(
        tmp_path,
        "--samplesheet",
        str(samplesheet),
        "--raw_layer",
        layer,
        "--min_donors_per_condition",
        "1",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((tmp_path / "results" / "run_summary.json").read_text())
    assert summary["raw_layer"] == layer
    assert summary["pseudobulk_count"] == 2


def test_nextflow_test_profile_publishes_differential_expression(tmp_path: Path) -> None:
    result = _run_nextflow(
        tmp_path,
        "-profile",
        "test",
        "--reference_condition",
        "control",
        "--test_condition",
        "disease",
    )

    assert result.returncode == 0, result.stdout + result.stderr
    output = tmp_path / "results"
    rows, columns, *_ = mminfo(output / "pseudobulk_counts.mtx")
    assert (rows, columns) == (4, 12)
    with (output / "sample_qc.csv").open(encoding="utf-8", newline="") as handle:
        qc_rows = list(csv.DictReader(handle))
    assert len(qc_rows) == 12
    assert sum(int(row["n_cells"]) for row in qc_rows) == 5000
    summary = json.loads((output / "differential_expression_summary.json").read_text())
    assert summary["status"] == "complete"
    assert {design["cell_type"]: design["status"] for design in summary["designs"]} == {
        "B cell": "READY",
        "T cell": "READY",
    }
    assert all(design["design"] == "~ batch + condition" for design in summary["designs"])

    with (output / "differential_expression.csv").open(newline="", encoding="utf-8") as handle:
        results = list(csv.DictReader(handle))
    assert len(results) == 8
    signal = {
        row["cell_type"]: float(row["log2FoldChange"])
        for row in results
        if row["gene_id"] == "ENSG000001"
    }
    assert signal.keys() == {"B cell", "T cell"}
    assert all(effect > 0 for effect in signal.values())


def test_nextflow_accepts_client_parameter_file(tmp_path: Path) -> None:
    example = PROJECT_ROOT / "assets" / "test" / "params.json"
    params = json.loads(example.read_text(encoding="utf-8"))
    params["min_cells_per_sample"] = 25
    params["min_donors_per_condition"] = 2
    params_path = tmp_path / "params.json"
    params_path.write_text(json.dumps(params), encoding="utf-8")

    result = _run_nextflow(tmp_path, "-params-file", str(params_path))

    assert result.returncode == 0, result.stdout + result.stderr
    summary = json.loads((tmp_path / "results" / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["sample_count"] == 6
    assert summary["min_cells_per_sample"] == 25
    assert summary["min_donors_per_condition"] == 2
    comparison = summary["differential_expression"]
    assert comparison["reference_condition"] == "control"
    assert comparison["test_condition"] == "disease"
    assert comparison["status"] == "complete"


def test_nextflow_cpu_profile_clusters_the_5000_cell_cohort(tmp_path: Path) -> None:
    pytest.importorskip("scanpy")
    pytest.importorskip("igraph")
    result = _run_nextflow(
        tmp_path, "-profile", "test,cpu", "--cluster",
        "--reference_condition", "control", "--test_condition", "disease",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    results = tmp_path / "results"
    output = results / "clustering"
    summary = json.loads((output / "cluster_summary.json").read_text(encoding="utf-8"))
    assert summary["backend"] == "cpu"
    assert summary["n_cells"] == 5000
    clustered = read_h5ad(output / "clustered.h5ad")
    fixture = PROJECT_ROOT / "assets" / "test"
    with (fixture / "samplesheet.csv").open(newline="", encoding="utf-8") as handle:
        sources = [read_h5ad(fixture / row["input"]) for row in csv.DictReader(handle)]
    expected = vstack([source.layers["counts"] for source in sources])
    assert (clustered.layers["counts"] != expected).nnz == 0
    assert clustered.obsm["X_umap"].shape == (5000, 2)
    assert np.isfinite(clustered.obsm["X_umap"]).all()
    assert mminfo(results / "pseudobulk_counts.mtx")[:2] == (4, 12)


@pytest.mark.skipif(
    os.environ.get("NEXTFLOW_TEST_DOCKER") != "1",
    reason="Set NEXTFLOW_TEST_DOCKER=1 after building nf-sc-pseudobulk:local",
)
def test_nextflow_docker_matches_native_analysis(tmp_path: Path) -> None:
    contrast = ("--reference_condition", "control", "--test_condition", "disease")
    native = tmp_path / "native"
    container = tmp_path / "container"
    for target, profiles in ((native, "test"), (container, "test,docker")):
        target.mkdir()
        trace = target / "trace.tsv"
        result = _run_nextflow(target, "-profile", profiles, "-with-trace", str(trace), *contrast)
        assert result.returncode == 0, result.stdout + result.stderr
        with trace.open(newline="", encoding="utf-8") as handle:
            assert [row["status"] for row in csv.DictReader(handle, delimiter="\t")] == ["COMPLETED"]
    docker_wrappers = list((container / "work").glob("*/*/.command.run"))
    assert len(docker_wrappers) == 1
    assert "docker run " in docker_wrappers[0].read_text()
    task_script = docker_wrappers[0].with_name(".command.sh").read_text().splitlines()
    assert any(line.startswith("python -m scripts.pseudobulk ") for line in task_script)

    native_output, container_output = native / "results", container / "results"
    for filename in (
        "sample_qc.csv",
        "pseudobulk_qc.csv",
        "batch_condition.csv",
        "pseudobulk_counts.mtx",
        "pseudobulk_features.tsv",
        "pseudobulk_samples.tsv",
        "differential_expression_designs.csv",
    ):
        assert (native_output / filename).read_bytes() == (container_output / filename).read_bytes()
    filename = "differential_expression.csv"
    with (
        (native_output / filename).open(newline="", encoding="utf-8") as native_handle,
        (container_output / filename).open(newline="", encoding="utf-8") as container_handle,
    ):
        expected = list(csv.DictReader(native_handle))
        actual = list(csv.DictReader(container_handle))
    assert len(actual) == len(expected) == 8
    for observed, reference in zip(actual, expected, strict=True):
        for key in ("baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"):
            value = reference.pop(key)
            result = observed.pop(key)
            if value:
                assert float(result) == pytest.approx(float(value), rel=1e-8, abs=1e-12)
            else:
                assert result == value
        assert observed == reference


def _assert_failed_without_outputs(
    result: subprocess.CompletedProcess[str], tmp_path: Path, expected_message: str
) -> None:
    output = tmp_path / "results"
    combined_output = result.stdout + result.stderr

    assert result.returncode != 0
    assert expected_message in combined_output
    assert not output.exists() or not any(output.iterdir())


def test_apptainer_profile_requires_an_image(tmp_path: Path) -> None:
    result = _run_nextflow(tmp_path, "-profile", "test,apptainer")
    _assert_failed_without_outputs(result, tmp_path, "Set process.container in the site configuration")


def test_nextflow_rejects_empty_samplesheet(tmp_path: Path) -> None:
    result = _run_invalid_samplesheet(tmp_path, [])

    _assert_failed_without_outputs(result, tmp_path, "The sample sheet contains no samples.")


def test_nextflow_rejects_missing_input_file(tmp_path: Path) -> None:
    result = _run_invalid_samplesheet(
        tmp_path,
        [
            {
                "sample_id": "sample_01",
                "donor_id": "donor_01",
                "condition": "control",
                "batch": "batch_a",
                "input": "missing.h5ad",
            }
        ],
    )

    _assert_failed_without_outputs(
        result,
        tmp_path,
        "Input file listed on row 2 does not exist: missing.h5ad",
    )


def test_nextflow_rejects_duplicate_sample_id(tmp_path: Path) -> None:
    sample_path = PROJECT_ROOT / "assets" / "test" / "control_01.h5ad"
    shutil.copyfile(sample_path, tmp_path / "first.h5ad")
    shutil.copyfile(sample_path, tmp_path / "second.h5ad")
    rows = [
        {
            "sample_id": "duplicate",
            "donor_id": "donor_01",
            "condition": "control",
            "batch": "batch_a",
            "input": "first.h5ad",
        },
        {
            "sample_id": "duplicate",
            "donor_id": "donor_02",
            "condition": "control",
            "batch": "batch_a",
            "input": "second.h5ad",
        },
    ]

    result = _run_invalid_samplesheet(tmp_path, rows)

    _assert_failed_without_outputs(
        result,
        tmp_path,
        "sample_id values must be unique. Duplicates: duplicate",
    )


def test_nextflow_rejects_reused_input_file(tmp_path: Path) -> None:
    shutil.copyfile(
        PROJECT_ROOT / "assets" / "test" / "control_01.h5ad",
        tmp_path / "sample.h5ad",
    )
    rows = [
        {
            "sample_id": sample_id,
            "donor_id": donor_id,
            "condition": "control",
            "batch": "batch_a",
            "input": "sample.h5ad",
        }
        for sample_id, donor_id in (("sample_01", "donor_01"), ("sample_02", "donor_02"))
    ]

    result = _run_invalid_samplesheet(tmp_path, rows)

    _assert_failed_without_outputs(
        result,
        tmp_path,
        "Each H5AD input file must appear only once in the sample sheet.",
    )


def test_nextflow_rejects_nested_input_path(tmp_path: Path) -> None:
    result = _run_invalid_samplesheet(
        tmp_path,
        [
            {
                "sample_id": "sample_01",
                "donor_id": "donor_01",
                "condition": "control",
                "batch": "batch_a",
                "input": "nested/sample.h5ad",
            }
        ],
    )

    _assert_failed_without_outputs(
        result,
        tmp_path,
        "input must be a file name beside the sample sheet",
    )
