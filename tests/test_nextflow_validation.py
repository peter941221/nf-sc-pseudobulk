from __future__ import annotations

import csv
import os
import shutil
import subprocess
from pathlib import Path

import pytest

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


def _run_invalid_samplesheet(tmp_path: Path, rows: list[dict[str, str]]) -> subprocess.CompletedProcess[str]:
    samplesheet = tmp_path / "samplesheet.csv"
    output = tmp_path / "results"
    _write_samplesheet(samplesheet, rows)
    environment = os.environ.copy()
    environment["NXF_ANSI_LOG"] = "false"

    return subprocess.run(
        [
            str(NEXTFLOW),
            "run",
            str(PROJECT_ROOT / "main.nf"),
            "--samplesheet",
            str(samplesheet),
            "--outdir",
            str(output),
            "-work-dir",
            str(tmp_path / "work"),
        ],
        cwd=PROJECT_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )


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
