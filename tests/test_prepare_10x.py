import csv
import gzip
import shutil
from pathlib import Path

import anndata as ad
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts.filter_cells import filter_cells
from scripts.prepare_10x import prepare_10x


@pytest.fixture
def tenx_manifest(tmp_path: Path) -> Path:
    source = tmp_path / "matrix-directory"
    source.mkdir()
    with gzip.open(source / "matrix.mtx.gz", "wt") as handle:
        handle.write(
            "%%MatrixMarket matrix coordinate integer general\n3 2 4\n1 1 2\n2 1 3\n3 1 99\n2 2 7\n"
        )
    (source / "barcodes.tsv").write_text("bc1\nbc2\n", encoding="utf-8")
    (source / "features.tsv").write_text(
        "g1\tGene A\tGene Expression\ng2\tMT-Gene\tGene Expression\nab\tAntibody\tAntibody Capture\n",
        encoding="utf-8",
    )
    (tmp_path / "labels.csv").write_text(
        "barcode,cell_type\nbc2,T cell\nbc1,B cell\n", encoding="utf-8"
    )
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "sample_id,donor_id,condition,batch,input,annotations\n"
        "sample-1,donor-1,control,batch-1,matrix-directory,labels.csv\n",
        encoding="utf-8",
    )
    return manifest


def test_import_10x_aligns_barcodes_and_keeps_only_gene_counts(tenx_manifest: Path) -> None:
    outdir = tenx_manifest.parent / "prepared"
    sheet = prepare_10x(tenx_manifest, outdir)
    with sheet.open(encoding="utf-8", newline="") as handle:
        (row,) = csv.DictReader(handle)
    assert row == {
        "sample_id": "sample-1",
        "donor_id": "donor-1",
        "condition": "control",
        "batch": "batch-1",
        "input": "sample_001.h5ad",
    }
    data = ad.read_h5ad(outdir / row["input"])
    assert list(data.obs_names) == ["bc1", "bc2"]
    assert list(data.obs["cell_type"]) == ["B cell", "T cell"]
    assert list(data.var_names) == ["g1", "g2"]
    assert list(data.var["gene_symbols"]) == ["Gene A", "MT-Gene"]
    counts = data.layers["counts"]
    assert isinstance(counts, csr_matrix) and counts.dtype.kind == "i"
    np.testing.assert_array_equal(counts.toarray(), [[2, 3], [0, 7]])


@pytest.mark.parametrize("allow_unlabeled", [False, True])
def test_import_10x_does_not_publish_partial_cohort(
    tenx_manifest: Path, allow_unlabeled: bool
) -> None:
    root = tenx_manifest.parent
    shutil.copytree(root / "matrix-directory", root / "second-directory")
    (root / "incomplete.csv").write_text("barcode,cell_type\nbc1,B cell\n", encoding="utf-8")
    with tenx_manifest.open("a", encoding="utf-8") as handle:
        handle.write("sample-2,donor-2,case,batch-1,second-directory,incomplete.csv\n")
    outdir = root / "prepared"
    with pytest.raises(ValueError, match="match every barcode exactly once"):
        prepare_10x(tenx_manifest, outdir, allow_unlabeled=allow_unlabeled)
    assert not outdir.exists()


def test_import_10x_rejects_noninteger_matrix(tenx_manifest: Path) -> None:
    root = tenx_manifest.parent
    with gzip.open(root / "matrix-directory" / "matrix.mtx.gz", "wt") as handle:
        handle.write("%%MatrixMarket matrix coordinate real general\n3 2 1\n1 1 1.5\n")
    with pytest.raises(ValueError, match="integer raw counts"):
        prepare_10x(tenx_manifest, root / "prepared")


def test_import_10x_unlabeled_cohort_can_run_cell_qc(tenx_manifest: Path) -> None:
    root = tenx_manifest.parent
    tenx_manifest.write_text(
        "sample_id,donor_id,condition,batch,input\n"
        "sample-1,donor-1,control,batch-1,matrix-directory\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="annotations"):
        prepare_10x(tenx_manifest, root / "prepared")
    sheet = prepare_10x(tenx_manifest, root / "prepared", allow_unlabeled=True)
    filtered_sheet = filter_cells(sheet, root / "filtered")
    data = ad.read_h5ad(filtered_sheet.parent / "sample_001.h5ad")
    assert "cell_type" not in data.obs
    assert list(data.obs_names) == ["bc1", "bc2"]
    assert list(data.var_names) == ["Gene A", "MT-Gene"]
    np.testing.assert_array_equal(data.layers["counts"].toarray(), [[2, 3], [0, 7]])
