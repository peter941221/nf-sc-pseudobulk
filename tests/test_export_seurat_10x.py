import csv
import shutil
import subprocess
from pathlib import Path

import anndata as ad
import numpy as np
import pytest

from scripts.prepare_10x import prepare_10x

EXPORTER = Path(__file__).resolve().parents[1] / "scripts" / "export_seurat_10x.R"
CREATE_FIXTURE = """
args <- commandArgs(trailingOnly = TRUE)
options(Seurat.object.assay.version = if (args[2] == "v3") "v3" else "v5")
values <- c(1234567890, 0, 7, 4, 1, 8, 3, 0)
if (args[2] == "empty") values[] <- 0
counts <- Matrix::Matrix(matrix(
    values, nrow = 2, dimnames = list(c("gene-b", "gene-a"), c("c3", "c1", "c2", "c4"))
), sparse = TRUE)
object <- SeuratObject::CreateSeuratObject(counts = counts)
object$review_label <- c("Type A", "Type B", "Type A", "Type B")
object[["RNA"]] <- SeuratObject::SetAssayData(
    object[["RNA"]], layer = "data", new.data = log1p(counts)
)
if (args[2] == "split") {
    object[["RNA"]] <- split(object[["RNA"]], f = c("a", "b", "b", "a"))
}
saveRDS(object, args[1])
"""


@pytest.fixture(scope="module")
def rscript():
    executable = shutil.which("Rscript")
    if executable is None:
        pytest.skip("Rscript is unavailable")
    check = subprocess.run(
        [executable, "-e", 'quit(status = !requireNamespace("SeuratObject", quietly = TRUE))'],
        capture_output=True,
        check=False,
    )
    if check.returncode != 0:
        pytest.skip("SeuratObject is unavailable")
    return executable


@pytest.mark.parametrize("assay_version", ["v3", "v5", "split", "empty"])
def test_export_seurat_raw_counts(rscript, tmp_path, assay_version):
    fixture = tmp_path / "fixture.R"
    fixture.write_text(CREATE_FIXTURE, encoding="utf-8")
    rds = tmp_path / "sample.rds"
    created = subprocess.run(
        [rscript, fixture, rds, assay_version], capture_output=True, text=True, check=False
    )
    assert created.returncode == 0, created.stderr
    output = tmp_path / "tenx"
    result = subprocess.run(
        [rscript, EXPORTER, rds, output, "RNA", "review_label"],
        capture_output=True,
        text=True,
        check=False,
    )
    if assay_version == "split":
        assert result.returncode != 0
        assert "one joined raw counts layer" in result.stderr
        assert not output.exists()
        return
    assert result.returncode == 0, result.stderr
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sample_id", "donor_id", "condition", "batch", "input", "annotations"])
        writer.writerow(["sample", "donor", "control", "batch", "tenx", "tenx/annotations.csv"])
    samplesheet = prepare_10x(manifest, tmp_path / "cohort")
    sample = ad.read_h5ad(samplesheet.parent / "sample_001.h5ad")
    assert list(sample.obs_names) == ["c3", "c1", "c2", "c4"]
    assert list(sample.var_names) == ["gene-b", "gene-a"]
    assert list(sample.obs["cell_type"]) == ["Type A", "Type B", "Type A", "Type B"]
    assert sample.layers["counts"].dtype.kind == "i"
    expected = np.array([[1234567890, 0], [7, 4], [1, 8], [3, 0]])
    if assay_version == "empty":
        expected.fill(0)
    np.testing.assert_array_equal(sample.layers["counts"].toarray(), expected)
