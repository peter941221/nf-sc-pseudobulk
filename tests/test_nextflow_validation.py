from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from anndata import read_h5ad
from scipy.io import mminfo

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


def _assert_failed_without_outputs(
    result: subprocess.CompletedProcess[str], tmp_path: Path, expected_message: str
) -> None:
    output = tmp_path / "results"
    combined_output = result.stdout + result.stderr

    assert result.returncode != 0
    assert expected_message in combined_output
    assert not output.exists() or not any(output.iterdir())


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
