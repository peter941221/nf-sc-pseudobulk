"""Predict cell types with a pinned local CellTypist model."""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd

from scripts.pseudobulk import _validate_counts


def annotate_cells(
    input_h5ad: Path,
    model: Path,
    model_sha256: str,
    outdir: Path,
    *,
    min_score: float = 0.5,
    gene_symbol_column: str | None = None,
) -> Path:
    if not 0 <= min_score <= 1:
        raise ValueError("min_score must be between 0 and 1.")
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    with model.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != model_sha256.lower():
        raise ValueError(f"Model SHA-256 mismatch for {model.name}.")

    import celltypist
    import scanpy as sc

    data = ad.read_h5ad(input_h5ad)
    if not data.n_obs or not data.obs_names.is_unique:
        raise ValueError("Input needs at least one cell and unique cell IDs.")
    if "counts" not in data.layers:
        raise ValueError("Input needs layers['counts'].")
    fields = ["predicted_cell_type", "annotation_score", "annotation_low_confidence"]
    if set(fields).intersection(data.obs.columns):
        raise ValueError("Input already contains annotation output columns.")
    symbols = data.var_names
    if gene_symbol_column is not None:
        symbols = pd.Index(data.var[gene_symbol_column].fillna("").astype(str))
    symbols = symbols.str.strip()
    if not symbols.is_unique or (symbols == "").any():
        raise ValueError("CellTypist needs unique, nonempty gene symbols.")
    counts = _validate_counts(data.layers["counts"], input_h5ad.name, "counts")
    if np.any(np.asarray(counts.sum(axis=1)).ravel() == 0):
        raise ValueError("Input contains zero-count cells. Run cell QC first.")
    query = ad.AnnData(
        counts.astype(np.float32),
        obs=pd.DataFrame(index=data.obs_names),
        var=pd.DataFrame(index=symbols),
    )
    sc.pp.normalize_total(query, target_sum=10_000)
    sc.pp.log1p(query)
    classifier = celltypist.models.Model.load(str(model))
    overlap = len(symbols.intersection(classifier.features))
    if not overlap:
        raise ValueError("No input gene symbols match the selected model.")
    result = celltypist.annotate(query, model=classifier, majority_voting=False)
    labels = result.predicted_labels["predicted_labels"].reindex(data.obs_names)
    probabilities = result.probability_matrix.reindex(data.obs_names)
    scores = np.asarray([probabilities.at[cell, label] for cell, label in labels.items()])
    if not np.isfinite(scores).all():
        raise ValueError("CellTypist returned missing or non-finite scores.")
    data.obs[fields[0]] = labels
    data.obs[fields[1]] = scores
    data.obs[fields[2]] = scores < min_score
    reference = "cell_type" in data.obs
    columns = [name for name in ("sample_id", "barcode", "cell_type", *fields) if name in data.obs]
    summary = {
        "model": model.name,
        "model_sha256": digest,
        "model_version": classifier.description.get("version"),
        "celltypist": version("celltypist"),
        "scanpy": version("scanpy"),
        "cells": data.n_obs,
        "model_genes": len(classifier.features),
        "matched_genes": overlap,
        "min_score": min_score,
        "low_confidence_cells": int(np.count_nonzero(scores < min_score)),
    }
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{outdir.name}-", dir=outdir.parent) as staging:
        output = Path(staging) / "output"
        output.mkdir()
        data.write_h5ad(output / "annotated.h5ad")
        data.obs[columns].to_csv(output / "annotations.csv", index_label="cell_id")
        if reference:
            pd.crosstab(data.obs["cell_type"], labels).to_csv(
                output / "reference_vs_prediction.csv"
            )
        (output / "annotation_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        output.rename(outdir)
    return outdir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5ad", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--gene-symbol-column")
    parser.add_argument("--min-score", type=float, default=0.5)
    try:
        print(annotate_cells(**vars(parser.parse_args())))
    except (ImportError, KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
