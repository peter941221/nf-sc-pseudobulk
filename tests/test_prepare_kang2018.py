from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scripts.prepare_kang2018 import prepare_kang2018


def _write_kang_source(path: Path, fractional: bool = False) -> None:
    rows = []
    expression = []
    for donor_index in range(4):
        for condition in ("ctrl", "stim"):
            for cell_index in range(8):
                rows.append(
                    {
                        "replicate": f"patient_{donor_index + 1}",
                        "label": condition,
                        "cell_type": "B cells" if cell_index < 4 else "T cells",
                    }
                )
                expression.append([5 + donor_index + (condition == "stim") * 3, 2 + cell_index])

    matrix = np.asarray(expression, dtype=float if fractional else np.int64)
    if fractional:
        matrix[0, 0] = 1.5
    obs = pd.DataFrame(rows, index=[f"cell_{index}" for index in range(len(rows))])
    obs["nCount_RNA"] = matrix.sum(axis=1)
    var = pd.DataFrame({"name": ["GENE1", "GENE2"]}, index=["GENE1", "GENE2"])
    adata = ad.AnnData(X=sparse.csr_matrix(matrix), obs=obs, var=var)
    adata.write_h5ad(path)


def test_prepare_kang_source_creates_paired_count_samples(tmp_path: Path) -> None:
    source = tmp_path / "kang.h5ad"
    output = tmp_path / "prepared"
    _write_kang_source(source)

    samplesheet_path = prepare_kang2018(source, output)

    samplesheet = pd.read_csv(samplesheet_path)
    assert len(samplesheet) == 8
    assert set(samplesheet["condition"]) == {"ctrl", "stim"}
    assert set(samplesheet["batch"]) == {"not_reported"}
    assert samplesheet.groupby("donor_id")["condition"].nunique().eq(2).all()
    for filename in samplesheet["input"]:
        sample = ad.read_h5ad(output / filename)
        assert "counts" in sample.layers
        assert sample.layers["counts"].dtype == np.dtype("int32")
        assert not sample.obsm
        assert list(sample.obs.columns) == ["cell_type"]
        assert set(sample.obs["cell_type"]) == {"B cells", "T cells"}


def test_prepare_kang_source_rejects_fractional_counts_before_output(tmp_path: Path) -> None:
    source = tmp_path / "kang.h5ad"
    output = tmp_path / "prepared"
    _write_kang_source(source, fractional=True)

    with pytest.raises(ValueError, match="integer raw counts"):
        prepare_kang2018(source, output)

    assert not output.exists()
