"""Export confidence and marker-expression evidence for cell type review."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd

from scripts.pseudobulk import _validate_counts


def _marker_summary(
    metadata: pd.DataFrame,
    groups: list[str],
    markers: list[str],
    raw: np.ndarray,
    normalized: np.ndarray,
) -> pd.DataFrame:
    rows = []
    grouper = groups[0] if len(groups) == 1 else groups
    for keys, indices in metadata.groupby(grouper, observed=True, dropna=False).indices.items():
        if len(groups) == 1:
            keys = (keys,)
        for gene, fraction, mean in zip(
            markers, (raw[indices] > 0).mean(axis=0), normalized[indices].mean(axis=0), strict=True
        ):
            rows.append((*keys, len(indices), gene, fraction, mean))
    return pd.DataFrame(
        rows, columns=[*groups, "cells", "gene", "detected_fraction", "mean_log1p_cp10k"]
    )


def review_annotation(
    input_h5ad: Path,
    outdir: Path,
    markers: list[str],
    *,
    group_by: str = "cell_type",
    gene_symbol_column: str | None = None,
) -> None:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if not markers or len(markers) != len(set(markers)):
        raise ValueError("Provide at least one marker and list each marker only once.")
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    data = ad.read_h5ad(input_h5ad)
    required = {group_by, "annotation_score", "annotation_low_confidence", "predicted_cell_type"}
    if missing := required.difference(data.obs.columns):
        raise ValueError(f"Missing annotation columns: {', '.join(sorted(missing))}.")
    if "counts" not in data.layers:
        raise ValueError("Input needs layers['counts'].")
    if not data.n_obs or data.obs[group_by].isna().any():
        raise ValueError("The plot grouping needs at least one cell and no missing labels.")
    scores = data.obs["annotation_score"].to_numpy(dtype=float)
    if not (np.isfinite(scores) & (scores >= 0) & (scores <= 1)).all():
        raise ValueError("Annotation scores must be finite and within [0, 1].")
    if gene_symbol_column is not None and gene_symbol_column not in data.var:
        raise ValueError(f"Unknown gene symbol column {gene_symbol_column!r}.")
    symbols = (
        data.var_names if gene_symbol_column is None else pd.Index(data.var[gene_symbol_column])
    )
    if not symbols.is_unique:
        raise ValueError("Gene identifiers must be unique for marker review.")
    if missing := set(markers).difference(symbols):
        raise ValueError(f"Markers missing from the input: {', '.join(sorted(missing))}.")

    counts = _validate_counts(data.layers["counts"], input_h5ad.name, "counts")
    totals = np.asarray(counts.sum(axis=1)).ravel()
    if np.any(totals <= 0):
        raise ValueError("Marker review requires positive total counts per cell.")
    raw = counts[:, symbols.get_indexer(markers)].toarray()
    normalized = np.log1p(raw * (10_000 / totals[:, None]))
    grouped = _marker_summary(data.obs, [group_by], markers, raw, normalized)
    strata = list(dict.fromkeys([group_by, "predicted_cell_type", "donor_id", "condition"]))
    detailed = _marker_summary(
        data.obs, [key for key in strata if key in data.obs], markers, raw, normalized
    )
    confidence = data.obs.groupby(group_by, observed=True).agg(
        cells=("annotation_score", "size"),
        median_score=("annotation_score", "median"),
        low_score_cells=("annotation_low_confidence", "sum"),
    )

    outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{outdir.name}-", dir=outdir.parent) as staging:
        output = Path(staging) / "review"
        output.mkdir()
        confidence.to_csv(output / "confidence_summary.csv")
        grouped.to_csv(output / "marker_expression.csv", index=False)
        detailed.to_csv(output / "marker_expression_stratified.csv", index=False)

        fig = Figure(figsize=(7, 4), layout="constrained")
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        ax.hist(scores, bins=np.linspace(0, 1, 21), color="#236879", edgecolor="white")
        ax.set(xlabel="CellTypist score", ylabel="Cells", xlim=(0, 1))
        fig.savefig(output / "annotation_scores.svg")

        labels = grouped[group_by].unique()
        fig = Figure(
            figsize=(max(7, len(markers) * 0.47 + 3), max(4, len(labels) * 0.40 + 2)),
            layout="constrained",
        )
        FigureCanvasAgg(fig)
        ax = fig.subplots()
        dots = ax.scatter(
            pd.Index(markers).get_indexer(grouped["gene"]),
            pd.Index(labels).get_indexer(grouped[group_by]),
            s=180 * grouped["detected_fraction"],
            c=grouped["mean_log1p_cp10k"],
            cmap="viridis",
            vmin=0,
        )
        ax.set_xticks(range(len(markers)), markers, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_title("Marker expression by cell group", loc="left")
        ax.set_xlabel("Marker gene · dot area represents fraction of cells with a count")
        fig.colorbar(dots, ax=ax, label="Mean log1p counts per 10,000")
        fig.savefig(output / "marker_dotplot.svg")
        fig.savefig(output / "marker_dotplot.pdf", dpi=300)
        output.rename(outdir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5ad", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--markers", nargs="+", required=True)
    parser.add_argument("--group-by", default="cell_type")
    parser.add_argument("--gene-symbol-column")
    try:
        review_annotation(**vars(parser.parse_args()))
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
