from __future__ import annotations

import csv
from pathlib import Path
from zlib import crc32

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse


@pytest.fixture
def sample_factory():
    def create_sample(
        directory: Path,
        sample_id: str,
        donor_id: str,
        condition: str,
        batch: str,
        cells_per_type: int = 24,
        gene_ids: tuple[str, ...] = ("ENSG1", "ENSG2", "MT-CO1", "ENSG4"),
        gene_symbols: tuple[str, ...] | None = None,
        include_counts_layer: bool = True,
        fractional: bool = False,
        variable_counts: bool = False,
    ) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        cell_types = np.repeat(["B cell", "T cell"], cells_per_type)
        rows = len(cell_types)
        values = np.zeros((rows, len(gene_ids)), dtype=np.float64 if fractional else np.int64)
        if variable_counts:
            donor_rng = np.random.default_rng(crc32(donor_id.encode("utf-8")))
            sample_rng = np.random.default_rng(crc32(sample_id.encode("utf-8")))
            donor_effect = donor_rng.lognormal(mean=0, sigma=0.15, size=len(gene_ids))
            base_means = np.linspace(8, 60, len(gene_ids)) * donor_effect
            if condition == "disease":
                base_means[0] *= 8
            values = sample_rng.poisson(base_means, size=(rows, len(gene_ids)))
        else:
            for gene_index, gene_id in enumerate(gene_ids):
                if gene_id in {"ENSG1", "IFITM1"}:
                    values[:, gene_index] = 8 if condition == "disease" else 4
                elif gene_id == "ENSG2":
                    values[:, gene_index] = 3
                elif gene_id.upper().startswith("MT-"):
                    values[:, gene_index] = 1
                else:
                    values[:, gene_index] = 2
        if fractional:
            values[0, 0] = 1.5

        obs = pd.DataFrame(
            {"cell_type": cell_types}, index=[f"{sample_id}_cell_{i}" for i in range(rows)]
        )
        var = pd.DataFrame(index=list(gene_ids))
        if gene_symbols is not None:
            var["gene_symbols"] = list(gene_symbols)
        adata = ad.AnnData(X=sparse.csr_matrix(values), obs=obs, var=var)
        if include_counts_layer:
            adata.layers["counts"] = sparse.csr_matrix(values)
        path = directory / f"{sample_id}.h5ad"
        adata.write_h5ad(path)
        return path

    return create_sample


@pytest.fixture
def write_samplesheet():
    def write(path: Path, rows: list[dict[str, str]]) -> Path:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["sample_id", "donor_id", "condition", "batch", "input"]
            )
            writer.writeheader()
            writer.writerows(rows)
        return path

    return write


@pytest.fixture
def cohort_factory(sample_factory, write_samplesheet):
    def create(
        directory: Path,
        disease_donors: int = 3,
        control_donors: int = 3,
        cells_per_type: int = 24,
        paired: bool = False,
        variable_counts: bool = False,
        gene_ids: tuple[str, ...] = ("ENSG1", "ENSG2", "MT-CO1", "ENSG4"),
        confounded_batch: bool = False,
    ):
        rows = []
        for condition, donor_count in (("control", control_donors), ("disease", disease_donors)):
            for index in range(1, donor_count + 1):
                sample_id = f"{condition}_{index:02d}"
                donor_id = f"P{index:02d}" if paired else f"{condition[0].upper()}{index:02d}"
                if confounded_batch:
                    batch = "batch_a" if condition == "control" else "batch_b"
                else:
                    batch = "batch_a" if index % 2 else "batch_b"
                input_path = sample_factory(
                    directory,
                    sample_id,
                    donor_id,
                    condition,
                    batch,
                    cells_per_type=cells_per_type,
                    gene_ids=gene_ids,
                    variable_counts=variable_counts,
                )
                rows.append(
                    {
                        "sample_id": sample_id,
                        "donor_id": donor_id,
                        "condition": condition,
                        "batch": batch,
                        "input": input_path.name,
                    }
                )
        samplesheet = write_samplesheet(directory / "samplesheet.csv", rows)
        return samplesheet, rows

    return create
