"""Convert 10x gene-expression Matrix Market directories to a workflow cohort."""

from __future__ import annotations

import argparse
import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from scripts.pseudobulk import REQUIRED_COLUMNS, _validate_counts


def _read_manifest(path: Path, *, allow_unlabeled: bool) -> list[dict[str, str]]:
    fields = (*REQUIRED_COLUMNS, "annotations")
    required = REQUIRED_COLUMNS if allow_unlabeled else fields
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(required).issubset(reader.fieldnames or ()):
            raise ValueError(f"The 10x manifest must include: {', '.join(required)}.")
        rows = [{key: (row.get(key) or "").strip() for key in fields} for row in reader]
    if not rows or any(not all(row[key] for key in required) for row in rows):
        raise ValueError("The 10x manifest must contain samples with all required fields filled.")
    for key in ("sample_id", "input"):
        values = [row[key] for row in rows]
        if key == "input":
            values = [(path.parent / value).resolve() for value in values]
        if len(set(values)) != len(values):
            raise ValueError(f"10x manifest {key} values must be unique.")
    return rows


def _matrix_file(source: Path, filename: str) -> Path:
    plain, compressed = source / filename, source / f"{filename}.gz"
    matches = [path for path in (plain, compressed) if path.is_file()]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {filename} or {filename}.gz in {source}.")
    return matches[0]


def _read_cell_types(labels_path: Path, barcodes: pd.Index, sample_id: str) -> pd.Series:
    labels = pd.read_csv(labels_path, dtype=str, keep_default_na=False)
    if not {"barcode", "cell_type"}.issubset(labels.columns):
        raise ValueError(f"Sample {sample_id!r} annotations require barcode and cell_type columns.")
    if labels["barcode"].duplicated().any() or set(labels["barcode"]) != set(barcodes):
        raise ValueError(f"Sample {sample_id!r} annotations must match every barcode exactly once.")
    cell_types = labels.set_index("barcode").loc[barcodes, "cell_type"].str.strip()
    if cell_types.eq("").any():
        raise ValueError(f"Sample {sample_id!r} cell type labels must be nonempty.")
    return cell_types


def _read_sample(source: Path, labels_path: Path | None, sample_id: str) -> ad.AnnData:
    matrix_path = _matrix_file(source, "matrix.mtx")
    tsv_options = {
        "sep": "\t",
        "header": None,
        "dtype": str,
        "keep_default_na": False,
        "skip_blank_lines": False,
    }
    barcodes = pd.read_csv(_matrix_file(source, "barcodes.tsv"), **tsv_options)
    features = pd.read_csv(_matrix_file(source, "features.tsv"), **tsv_options)
    if barcodes.shape[1] != 1 or features.shape[1] != 3:
        raise ValueError(f"Sample {sample_id!r} requires barcodes and three-column 10x features.")
    barcodes = pd.Index(barcodes[0])
    if not barcodes.is_unique or (barcodes.str.strip() == "").any():
        raise ValueError(f"Sample {sample_id!r} barcodes must be unique and nonempty.")

    opener = gzip.open if matrix_path.suffix == ".gz" else open
    with opener(matrix_path, "rb") as handle:
        matrix = mmread(handle)
    if not sparse.issparse(matrix) or matrix.shape != (len(features), len(barcodes)):
        raise ValueError(
            f"Sample {sample_id!r} matrix must be sparse with shape features by barcodes."
        )
    if matrix.dtype.kind != "i":
        raise ValueError(f"Sample {sample_id!r} matrix must contain integer raw counts.")
    counts = _validate_counts(matrix, sample_id, "10x matrix").T.tocsr()
    if counts.nnz != matrix.nnz:
        raise ValueError(f"Sample {sample_id!r} matrix contains duplicate coordinates.")

    gene_expression = features[2].eq("Gene Expression").to_numpy()
    genes = features.loc[gene_expression]
    ids = pd.Index(genes[0], name="feature_id")
    if ids.empty or not ids.is_unique or (ids.str.strip() == "").any():
        raise ValueError(
            f"Sample {sample_id!r} gene expression feature IDs must be unique and nonempty."
        )

    obs = pd.DataFrame(index=barcodes.rename("barcode"))
    if labels_path is not None:
        obs["cell_type"] = _read_cell_types(labels_path, barcodes, sample_id).to_numpy()
    var = pd.DataFrame({"gene_symbols": genes[1].to_numpy()}, index=ids)
    counts = counts[:, gene_expression].tocsr()
    sample = ad.AnnData(X=counts, obs=obs, var=var)
    sample.layers["counts"] = counts
    return sample


def prepare_10x(manifest: Path, outdir: Path, *, allow_unlabeled: bool = False) -> Path:
    """Publish the complete H5AD cohort after every input has been validated."""
    rows = _read_manifest(manifest, allow_unlabeled=allow_unlabeled)
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{outdir.name}-", dir=outdir.parent) as staging:
        cohort = Path(staging) / "cohort"
        cohort.mkdir()
        feature_ids = None
        with (cohort / "samplesheet.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for index, row in enumerate(rows, start=1):
                labels_path = manifest.parent / row["annotations"] if row["annotations"] else None
                sample = _read_sample(
                    manifest.parent / row["input"],
                    labels_path,
                    row["sample_id"],
                )
                sample_features = set(sample.var_names)
                if feature_ids is not None and feature_ids != sample_features:
                    raise ValueError(f"Sample {row['sample_id']!r} has a different feature-ID set.")
                feature_ids = sample_features
                filename = f"sample_{index:03d}.h5ad"
                sample.write_h5ad(cohort / filename)
                writer.writerow({**row, "input": filename})
        cohort.rename(outdir)
    return outdir / "samplesheet.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument(
        "--allow-unlabeled", action="store_true", help="Allow samples with no annotation file."
    )
    args = parser.parse_args()
    try:
        samplesheet = prepare_10x(**vars(args))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Prepared 10x sample sheet: {samplesheet}")


if __name__ == "__main__":
    main()
