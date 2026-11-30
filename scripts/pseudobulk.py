#!/usr/bin/env python3
"""Validate annotated H5AD samples and create donor-level pseudo-bulk counts."""

from __future__ import annotations

import argparse
import csv
import json
import platform
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite

from scripts.differential_expression import run_differential_expression
from scripts.gpu_qc import CudaRowMetrics

REQUIRED_COLUMNS = ("sample_id", "donor_id", "condition", "batch", "input")


@dataclass(frozen=True)
class Sample:
    sample_id: str
    donor_id: str
    condition: str
    batch: str
    input_name: str


def load_samplesheet(samplesheet_path: Path, input_dir: Path) -> list[Sample]:
    """Read the strict v0.1 sample sheet and resolve sibling H5AD inputs."""
    with samplesheet_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        if not fieldnames:
            raise ValueError("The sample sheet is empty or has no header.")
        if len(fieldnames) != len(set(fieldnames)):
            raise ValueError("The sample sheet contains duplicate column names.")

        missing = [name for name in REQUIRED_COLUMNS if name not in fieldnames]
        if missing:
            raise ValueError(f"The sample sheet is missing required columns: {', '.join(missing)}")

        samples: list[Sample] = []
        for line_number, row in enumerate(reader, start=2):
            values = {name: (row.get(name) or "").strip() for name in REQUIRED_COLUMNS}
            empty = [name for name, value in values.items() if not value]
            if empty:
                raise ValueError(
                    f"Sample sheet row {line_number} has empty fields: {', '.join(empty)}"
                )

            input_path = Path(values["input"])
            if (
                input_path.is_absolute()
                or input_path.name != values["input"]
                or values["input"] in {".", ".."}
            ):
                raise ValueError(
                    f"Sample sheet row {line_number} input must be a file name beside the sample sheet."
                )
            if input_path.suffix.lower() != ".h5ad":
                raise ValueError(
                    f"Sample sheet row {line_number} input must have the .h5ad extension."
                )

            resolved_input = input_dir / input_path.name
            if not resolved_input.is_file():
                raise ValueError(
                    f"Input file listed on row {line_number} does not exist: {input_path.name}"
                )

            samples.append(
                Sample(
                    sample_id=values["sample_id"],
                    donor_id=values["donor_id"],
                    condition=values["condition"],
                    batch=values["batch"],
                    input_name=input_path.name,
                )
            )

    if not samples:
        raise ValueError("The sample sheet contains no samples.")
    duplicate_ids = sorted(
        sample_id
        for sample_id, count in Counter(sample.sample_id for sample in samples).items()
        if count > 1
    )
    if duplicate_ids:
        raise ValueError(f"sample_id values must be unique. Duplicates: {', '.join(duplicate_ids)}")

    input_names = [sample.input_name for sample in samples]
    if len(input_names) != len(set(input_names)):
        raise ValueError("Each H5AD input file must appear only once in the sample sheet.")

    return samples


def _validate_counts(matrix: Any, sample_id: str, raw_layer: str) -> Any:
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise ValueError(
            f"Sample {sample_id} layer {raw_layer!r} must contain real numeric counts."
        )
    if values.size and not np.isfinite(values).all():
        raise ValueError(f"Sample {sample_id} layer {raw_layer!r} contains non-finite values.")
    if values.size and (values < 0).any():
        raise ValueError(f"Sample {sample_id} layer {raw_layer!r} contains negative values.")
    if values.size and not np.equal(values, np.floor(values)).all():
        raise ValueError(f"Sample {sample_id} layer {raw_layer!r} must contain integer raw counts.")
    return sparse.csr_matrix(matrix, dtype=np.int64)


def _mitochondrial_mask(adata: ad.AnnData, gene_ids: pd.Index) -> tuple[np.ndarray, str]:
    for column in ("gene_symbols", "gene_symbol", "symbol", "gene_name"):
        if column not in adata.var:
            continue

        symbols = adata.var[column].astype("string")
        has_symbol = symbols.notna() & symbols.str.strip().ne("")
        if has_symbol.any():
            identifiers = gene_ids.to_numpy(dtype=object, copy=True)
            identifiers[has_symbol.to_numpy()] = symbols[has_symbol].astype(str).to_numpy()
            mask = np.asarray(pd.Series(identifiers).str.upper().str.startswith("MT-"), dtype=bool)
            return mask, f"var.{column} with feature-ID fallback"

    mask = np.asarray(gene_ids.str.upper().str.startswith("MT-"), dtype=bool)
    return mask, "feature IDs"


def _row_metrics(
    matrix: Any, mitochondrial_mask: np.ndarray, cuda: CudaRowMetrics | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if cuda is not None:
        total_counts, detected_genes, mitochondrial_counts = cuda(matrix, mitochondrial_mask)
    elif sparse.issparse(matrix):
        total_counts = np.asarray(matrix.sum(axis=1)).ravel()
        detected_genes = np.asarray((matrix > 0).sum(axis=1)).ravel()
    else:
        dense = np.asarray(matrix)
        total_counts = dense.sum(axis=1)
        detected_genes = (dense > 0).sum(axis=1)

    if mitochondrial_mask.any():
        if cuda is None:
            if sparse.issparse(matrix):
                mitochondrial_counts = np.asarray(matrix[:, mitochondrial_mask].sum(axis=1)).ravel()
            else:
                mitochondrial_counts = np.asarray(matrix)[:, mitochondrial_mask].sum(axis=1)
        percent_mito = np.divide(
            mitochondrial_counts * 100,
            total_counts,
            out=np.zeros_like(total_counts, dtype=float),
            where=total_counts > 0,
        )
    else:
        percent_mito = np.full(matrix.shape[0], np.nan)

    return total_counts, detected_genes, percent_mito


def run_analysis(
    samplesheet_path: Path,
    input_dir: Path,
    raw_layer: str,
    min_cells_per_sample: int,
    min_donors_per_condition: int,
    outdir: Path,
    reference_condition: str | None = None,
    test_condition: str | None = None,
    qc_backend: str = "cpu",
) -> dict[str, Any]:
    if qc_backend not in {"cpu", "cuda"}:
        raise ValueError("qc_backend must be cpu or cuda.")
    if min_cells_per_sample < 1:
        raise ValueError("min_cells_per_sample must be at least 1.")
    if min_donors_per_condition < 1:
        raise ValueError("min_donors_per_condition must be at least 1.")
    if bool(reference_condition) != bool(test_condition):
        raise ValueError("Set both reference_condition and test_condition to run differential expression.")

    samples = load_samplesheet(samplesheet_path, input_dir)
    cuda = CudaRowMetrics() if qc_backend == "cuda" else None
    sample_conditions = sorted({sample.condition for sample in samples})
    reference_genes: pd.Index | None = None
    donor_groups: dict[tuple[str, str, str], dict[str, Any]] = {}
    sample_qc_rows: list[dict[str, Any]] = []
    sample_pairs: list[tuple[str, str]] = []
    mitochondrial_sources: set[str] = set()

    for sample in samples:
        adata = ad.read_h5ad(input_dir / sample.input_name)
        if raw_layer not in adata.layers:
            raise ValueError(f"Sample {sample.sample_id} has no AnnData layer named {raw_layer!r}.")
        if "cell_type" not in adata.obs:
            raise ValueError(
                f"Sample {sample.sample_id} is missing the required obs column 'cell_type'."
            )

        raw_gene_ids = pd.Index(adata.var_names)
        if raw_gene_ids.hasnans:
            raise ValueError(f"Sample {sample.sample_id} has missing feature identifiers.")
        gene_ids = raw_gene_ids.astype(str)
        if len(gene_ids) == 0 or (gene_ids.str.strip() == "").any():
            raise ValueError(f"Sample {sample.sample_id} has empty or missing feature identifiers.")
        if not gene_ids.is_unique:
            raise ValueError(f"Sample {sample.sample_id} has duplicate feature identifiers.")
        if reference_genes is None:
            reference_genes = gene_ids
        elif set(gene_ids) != set(reference_genes):
            raise ValueError(
                f"Sample {sample.sample_id} does not contain the same feature identifiers as the first sample."
            )

        counts = _validate_counts(adata.layers[raw_layer], sample.sample_id, raw_layer)
        if counts.shape != adata.shape:
            raise ValueError(
                f"Sample {sample.sample_id} count layer shape does not match its AnnData object."
            )
        if not gene_ids.equals(reference_genes):
            counts = counts[:, gene_ids.get_indexer(reference_genes)]

        cell_types = adata.obs["cell_type"]
        if cell_types.isna().any() or cell_types.astype(str).str.strip().eq("").any():
            raise ValueError(f"Sample {sample.sample_id} has missing or empty cell_type labels.")
        cell_types = cell_types.astype(str).to_numpy()
        mitochondrial_mask, mitochondrial_source = _mitochondrial_mask(adata, gene_ids)
        mitochondrial_sources.add(mitochondrial_source)
        if not gene_ids.equals(reference_genes):
            mitochondrial_mask = mitochondrial_mask[gene_ids.get_indexer(reference_genes)]
        total_counts, detected_genes, percent_mito = _row_metrics(counts, mitochondrial_mask, cuda)

        for cell_type in sorted(set(cell_types)):
            cell_mask = cell_types == cell_type
            cell_count = int(cell_mask.sum())
            eligible = cell_count >= min_cells_per_sample
            sample_qc_rows.append(
                {
                    "sample_id": sample.sample_id,
                    "donor_id": sample.donor_id,
                    "condition": sample.condition,
                    "batch": sample.batch,
                    "cell_type": cell_type,
                    "n_cells": cell_count,
                    "median_total_counts": float(np.median(total_counts[cell_mask])),
                    "median_detected_genes": float(np.median(detected_genes[cell_mask])),
                    "median_pct_mito": (
                        float(np.nanmedian(percent_mito[cell_mask]))
                        if np.isfinite(percent_mito[cell_mask]).any()
                        else np.nan
                    ),
                    "mitochondrial_feature_source": mitochondrial_source,
                    "min_cells_per_sample": min_cells_per_sample,
                    "status": "PASS" if eligible else "LOW_CELL_COUNT",
                }
            )

            if not eligible:
                continue

            group_key = (sample.donor_id, sample.condition, cell_type)
            cell_counts = counts[cell_mask].sum(axis=0)
            cell_counts = sparse.csr_matrix(np.asarray(cell_counts).reshape(1, -1), dtype=np.int64)
            if group_key not in donor_groups:
                donor_groups[group_key] = {
                    "counts": cell_counts,
                    "n_cells": cell_count,
                    "sample_ids": {sample.sample_id},
                    "batches": {sample.batch},
                }
            else:
                donor_groups[group_key]["counts"] += cell_counts
                donor_groups[group_key]["n_cells"] += cell_count
                donor_groups[group_key]["sample_ids"].add(sample.sample_id)
                donor_groups[group_key]["batches"].add(sample.batch)

        sample_pairs.append((sample.condition, sample.batch))

    if reference_genes is None:
        raise RuntimeError(
            "No reference feature set was initialized despite a non-empty sample sheet."
        )
    all_cell_types = sorted({row["cell_type"] for row in sample_qc_rows})
    donors_per_group: dict[tuple[str, str], int] = {}
    for cell_type in all_cell_types:
        for condition in sample_conditions:
            donors_per_group[(cell_type, condition)] = len(
                {
                    donor_id
                    for donor_id, group_condition, group_cell_type in donor_groups
                    if group_condition == condition and group_cell_type == cell_type
                }
            )

    passing_cell_types = {
        cell_type
        for cell_type in all_cell_types
        if all(
            donors_per_group[(cell_type, condition)] >= min_donors_per_condition
            for condition in sample_conditions
        )
    }

    pseudobulk_qc_rows: list[dict[str, Any]] = []
    matrix_groups: list[tuple[tuple[str, str, str], dict[str, Any]]] = []
    for key in sorted(donor_groups):
        donor_id, condition, cell_type = key
        group = donor_groups[key]
        passes_donor_gate = cell_type in passing_cell_types
        pseudobulk_qc_rows.append(
            {
                "donor_id": donor_id,
                "condition": condition,
                "cell_type": cell_type,
                "n_cells": group["n_cells"],
                "n_donors_in_condition": donors_per_group[(cell_type, condition)],
                "min_donors_per_condition": min_donors_per_condition,
                "status": "PASS" if passes_donor_gate else "INSUFFICIENT_DONORS",
            }
        )
        if passes_donor_gate:
            matrix_groups.append((key, group))

    condition_values = sorted({condition for condition, _ in sample_pairs})
    batch_values = sorted({batch for _, batch in sample_pairs})
    contingency_rows = [
        {
            "condition": condition,
            "batch": batch,
            "n_samples": sum(
                observed_condition == condition and observed_batch == batch
                for observed_condition, observed_batch in sample_pairs
            ),
        }
        for condition in condition_values
        for batch in batch_values
    ]
    sample_metadata_rows: list[dict[str, Any]] = []
    count_columns = [group["counts"].T for _, group in matrix_groups]
    for number, (key, group) in enumerate(matrix_groups, start=1):
        donor_id, condition, cell_type = key
        sample_metadata_rows.append(
            {
                "pseudobulk_id": f"PB{number:06d}",
                "donor_id": donor_id,
                "condition": condition,
                "cell_type": cell_type,
                "n_cells": group["n_cells"],
                "batch": (
                    next(iter(group["batches"]))
                    if len(group["batches"]) == 1
                    else ";".join(sorted(group["batches"]))
                ),
                "sample_ids": ";".join(sorted(group["sample_ids"])),
                "batches": ";".join(sorted(group["batches"])),
            }
        )

    count_matrix = (
        sparse.hstack(count_columns, format="csr")
        if count_columns
        else sparse.csr_matrix((len(reference_genes), 0), dtype=np.int64)
    )

    differential_expression = pd.DataFrame()
    design_summary = pd.DataFrame()
    differential_expression_summary: dict[str, Any] = {
        "status": "not_requested",
        "reference_condition": reference_condition,
        "test_condition": test_condition,
    }
    if reference_condition and test_condition:
        if set(sample_conditions) != {reference_condition, test_condition}:
            raise ValueError(
                "Differential expression requires exactly the requested two conditions. "
                f"Observed {sample_conditions}, requested {[reference_condition, test_condition]}."
            )
        differential_expression, design_summary = run_differential_expression(
            count_matrix=count_matrix,
            feature_ids=reference_genes.astype(str).tolist(),
            sample_metadata=pd.DataFrame(
                sample_metadata_rows,
                columns=["pseudobulk_id", "donor_id", "condition", "cell_type", "batch"],
            ),
            reference_condition=reference_condition,
            test_condition=test_condition,
            min_donors_per_condition=min_donors_per_condition,
        )
        ready_design_count = int(design_summary["status"].eq("READY").sum())
        if design_summary.empty:
            differential_expression_status = "no_eligible_cell_types"
        elif ready_design_count == len(design_summary):
            differential_expression_status = "complete"
        elif ready_design_count:
            differential_expression_status = "partial"
        else:
            differential_expression_status = "not_estimable"
        differential_expression_summary = {
            "status": differential_expression_status,
            "reference_condition": reference_condition,
            "test_condition": test_condition,
            "cell_type_count": len(design_summary),
            "designs": design_summary.to_dict(orient="records"),
        }

    outdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sample_qc_rows).to_csv(outdir / "sample_qc.csv", index=False)
    pd.DataFrame(
        pseudobulk_qc_rows,
        columns=[
            "donor_id",
            "condition",
            "cell_type",
            "n_cells",
            "n_donors_in_condition",
            "min_donors_per_condition",
            "status",
        ],
    ).to_csv(outdir / "pseudobulk_qc.csv", index=False)
    pd.DataFrame(contingency_rows).to_csv(outdir / "batch_condition.csv", index=False)
    mmwrite(outdir / "pseudobulk_counts.mtx", count_matrix)
    pd.DataFrame({"gene_id": reference_genes}).to_csv(
        outdir / "pseudobulk_features.tsv", sep="\t", index=False
    )
    pd.DataFrame(
        sample_metadata_rows,
        columns=[
            "pseudobulk_id",
            "donor_id",
            "condition",
            "cell_type",
            "n_cells",
            "batch",
            "sample_ids",
            "batches",
        ],
    ).to_csv(outdir / "pseudobulk_samples.tsv", sep="\t", index=False)
    differential_expression.to_csv(outdir / "differential_expression.csv", index=False)
    design_summary.to_csv(outdir / "differential_expression_designs.csv", index=False)
    (outdir / "differential_expression_summary.json").write_text(
        json.dumps(differential_expression_summary, indent=2) + "\n", encoding="utf-8"
    )

    summary = {
        "status": "complete" if matrix_groups else "no_eligible_pseudobulk_groups",
        "sample_count": len(samples),
        "feature_count": len(reference_genes),
        "cell_type_count": len(all_cell_types),
        "eligible_cell_type_count": len(passing_cell_types),
        "pseudobulk_count": len(matrix_groups),
        "raw_layer": raw_layer,
        "qc_backend": qc_backend,
        "min_cells_per_sample": min_cells_per_sample,
        "min_donors_per_condition": min_donors_per_condition,
        "mitochondrial_feature_sources": sorted(mitochondrial_sources),
        "differential_expression": differential_expression_summary,
        "software": {
            "python": platform.python_version(),
            "anndata": version("anndata"),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": version("scipy"),
            "pydeseq2": version("pydeseq2"),
        },
    }
    if cuda is not None:
        summary["qc_device"] = cuda.device_name
        summary["software"]["cupy"] = cuda.cupy.__version__
    (outdir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samplesheet", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--raw-layer", default="counts")
    parser.add_argument("--min-cells-per-sample", type=int, default=20)
    parser.add_argument("--min-donors-per-condition", type=int, default=3)
    parser.add_argument("--reference-condition")
    parser.add_argument("--test-condition")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--qc-backend", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    run_analysis(
        samplesheet_path=args.samplesheet,
        input_dir=args.input_dir,
        raw_layer=args.raw_layer,
        min_cells_per_sample=args.min_cells_per_sample,
        min_donors_per_condition=args.min_donors_per_condition,
        outdir=args.outdir,
        reference_condition=args.reference_condition,
        test_condition=args.test_condition,
        qc_backend=args.qc_backend,
    )


if __name__ == "__main__":
    main()
