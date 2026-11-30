#!/usr/bin/env python3
"""Convert the Kang 2018 annotated AnnData cohort to the v0.1 input contract."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
from scipy import sparse

REQUIRED_OBS_COLUMNS = ("replicate", "label", "cell_type", "nCount_RNA")


def prepare_kang2018(input_h5ad: Path, output_dir: Path) -> Path:
    """Write one raw-count H5AD and sample-sheet row per donor-condition pair."""
    if not input_h5ad.is_file():
        raise ValueError(f"Input H5AD file does not exist: {input_h5ad}")
    if output_dir.exists():
        raise ValueError(f"Output directory already exists: {output_dir}")

    source = ad.read_h5ad(input_h5ad)
    missing_columns = [column for column in REQUIRED_OBS_COLUMNS if column not in source.obs]
    if missing_columns:
        raise ValueError(f"The source H5AD is missing required obs columns: {', '.join(missing_columns)}")

    for column in ("replicate", "label", "cell_type"):
        values = source.obs[column]
        if values.isna().any() or values.astype(str).str.strip().eq("").any():
            raise ValueError(f"The source H5AD has missing or empty values in obs[{column!r}].")

    conditions = set(source.obs["label"].astype(str))
    if conditions != {"ctrl", "stim"}:
        raise ValueError(f"Expected the Kang 2018 ctrl/stim conditions, observed {sorted(conditions)}.")

    counts = source.X
    values = counts.data if sparse.issparse(counts) else np.asarray(counts)
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise ValueError("Source expression values must be real numeric counts.")
    if values.size and (not np.isfinite(values).all() or (values < 0).any()):
        raise ValueError("Source expression values must be finite and non-negative.")
    if values.size and not np.equal(values, np.floor(values)).all():
        raise ValueError("Source expression values must be integer raw counts.")
    if values.size and values.max() > np.iinfo(np.int32).max:
        raise ValueError("Source counts exceed the int32 storage range.")

    if not source.var_names.is_unique:
        raise ValueError("Source feature identifiers must be unique.")

    observed_totals = np.asarray(counts.sum(axis=1)).ravel()
    reported_totals = source.obs["nCount_RNA"].to_numpy(dtype=float)
    if not np.array_equal(observed_totals, reported_totals):
        raise ValueError("Source expression row sums do not match obs['nCount_RNA'].")

    donor_conditions = source.obs.groupby("replicate", observed=True)["label"].agg(
        lambda labels: set(labels.astype(str))
    )
    incomplete_donors = sorted(
        str(donor_id) for donor_id, labels in donor_conditions.items() if labels != conditions
    )
    if incomplete_donors:
        raise ValueError(
            "Every donor must have both control and stimulated samples. "
            f"Incomplete donors: {', '.join(incomplete_donors)}"
        )

    samplesheet_rows: list[dict[str, str]] = []
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temporary_name:
        temporary_dir = Path(temporary_name)
        for donor_id in sorted(source.obs["replicate"].astype(str).unique()):
            if not re.fullmatch(r"[A-Za-z0-9._-]+", donor_id):
                raise ValueError(f"Donor ID is not safe for a sample file name: {donor_id!r}")
            for condition in ("ctrl", "stim"):
                mask = (source.obs["replicate"].astype(str) == donor_id) & (
                    source.obs["label"].astype(str) == condition
                )
                sample_id = f"{donor_id}_{condition}"
                if not re.fullmatch(r"[A-Za-z0-9._-]+", sample_id):
                    raise ValueError(f"Sample ID is not safe for a sample file name: {sample_id!r}")

                cell_indices = np.flatnonzero(mask.to_numpy())
                raw_counts = sparse.csr_matrix(source.X[cell_indices], dtype=np.int32)
                obs = source.obs.iloc[cell_indices][["cell_type"]].copy()
                obs["cell_type"] = obs["cell_type"].astype(str)
                var = source.var[["name"]].copy() if "name" in source.var else source.var.iloc[:, 0:0].copy()
                if "name" in var:
                    var["gene_symbols"] = var["name"].astype(str)

                adata = ad.AnnData(X=raw_counts, obs=obs, var=var)
                adata.layers["counts"] = raw_counts.copy()

                filename = f"{sample_id}.h5ad"
                adata.write_h5ad(temporary_dir / filename)
                samplesheet_rows.append(
                    {
                        "sample_id": sample_id,
                        "donor_id": donor_id,
                        "condition": condition,
                        "batch": "not_reported",
                        "input": filename,
                    }
                )

        samplesheet_path = temporary_dir / "samplesheet.csv"
        with samplesheet_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["sample_id", "donor_id", "condition", "batch", "input"],
            )
            writer.writeheader()
            writer.writerows(samplesheet_rows)

        temporary_dir.rename(output_dir)

    return output_dir / "samplesheet.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5ad", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    arguments = parser.parse_args()
    samplesheet_path = prepare_kang2018(arguments.input_h5ad, arguments.outdir)
    print(f"Prepared paired donor samplesheet: {samplesheet_path}")


if __name__ == "__main__":
    main()
