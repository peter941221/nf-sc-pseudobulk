from __future__ import annotations

import csv
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse


def main() -> None:
    fixture_dir = Path(__file__).resolve().parents[1] / "assets" / "test"
    fixture_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    genes = ["ENSG000001", "ENSG000002", "MT-CO1", "ENSG000004"]

    for condition, donor_prefix in (("control", "C"), ("disease", "D")):
        for index in range(1, 4):
            sample_id = f"{condition}_{index:02d}"
            donor_id = f"{donor_prefix}{index:02d}"
            batch = "batch_a" if index in (1, 3) else "batch_b"
            cell_types = np.repeat(["B cell", "T cell"], 24)
            values = np.zeros((len(cell_types), len(genes)), dtype=np.int32)
            values[:, 0] = 8 if condition == "disease" else 4
            values[:, 1] = 3
            values[:, 2] = 1
            values[:, 3] = 2
            obs = pd.DataFrame(
                {"cell_type": cell_types},
                index=[f"{sample_id}_cell_{cell}" for cell in range(len(cell_types))],
            )
            adata = ad.AnnData(
                X=sparse.csr_matrix(values),
                obs=obs,
                var=pd.DataFrame(index=genes),
            )
            adata.layers["counts"] = sparse.csr_matrix(values)
            adata.write_h5ad(fixture_dir / f"{sample_id}.h5ad")
            rows.append(
                {
                    "sample_id": sample_id,
                    "donor_id": donor_id,
                    "condition": condition,
                    "batch": batch,
                    "input": f"{sample_id}.h5ad",
                }
            )

    with (fixture_dir / "samplesheet.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["sample_id", "donor_id", "condition", "batch", "input"]
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
