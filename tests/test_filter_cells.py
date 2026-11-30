from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from scripts.filter_cells import filter_cells


def test_cell_filter_preserves_counts_and_audits_exclusions(
    tmp_path: Path, write_samplesheet
) -> None:
    rows = [[10, 1], [11, 1], [12, 1], [13, 1], [14, 1], [15, 1], [0, 0], [1, 0], [2, 100]]
    matrix = csr_matrix(rows, dtype=np.int64)
    sample = ad.AnnData(
        matrix,
        obs=pd.DataFrame({"cell_type": "B cell"}, index=[f"cell{i}" for i in range(len(rows))]),
        var=pd.DataFrame(index=["gene", "MT-gene"]),
    )
    sample.layers["counts"] = matrix
    sample.write_h5ad(tmp_path / "sample.h5ad")
    samplesheet = write_samplesheet(
        tmp_path / "samplesheet.csv",
        [
            {
                "sample_id": "sample",
                "donor_id": "donor",
                "batch": "batch",
                "condition": "control",
                "input": "sample.h5ad",
            }
        ],
    )

    output = filter_cells(samplesheet, tmp_path / "filtered")

    audit = pd.read_csv(output.parent / "cell_qc.csv", keep_default_na=False).set_index("barcode")
    assert list(audit.index) == list(sample.obs_names)
    assert audit.loc["cell6", "reason"] == "ZERO_COUNTS"
    assert "LOW_COUNTS" in audit.loc["cell7", "reason"]
    assert "HIGH_MITOCHONDRIAL_PERCENT" in audit.loc["cell8", "reason"]
    filtered = ad.read_h5ad(output.parent / "sample_001.h5ad")
    assert list(filtered.obs_names) == [f"cell{i}" for i in range(6)]
    assert (filtered.layers["counts"] != matrix[:6]).nnz == 0
    summary = pd.read_csv(output.parent / "cell_qc_summary.csv").iloc[0]
    assert summary["cells_before"] == 9
    assert summary["cells_retained"] == 6
    assert summary["status"] == "LOW_RETENTION"


def test_cell_filter_skips_undefined_thresholds(tmp_path: Path, cohort_factory) -> None:
    sheet, _ = cohort_factory(tmp_path / "input", gene_ids=("gene1", "gene2"))

    output = filter_cells(sheet, tmp_path / "filtered")

    audit = pd.read_csv(output.parent / "cell_qc.csv")
    assert audit["pct_mito"].isna().all()
    assert audit["retained"].all()
    summary = pd.read_csv(output.parent / "cell_qc_summary.csv")
    assert summary["min_log1p_counts"].isna().all()
    assert summary["status"].eq("PASS").all()
