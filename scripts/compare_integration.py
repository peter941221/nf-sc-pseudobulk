"""Compare PCA, Harmony and scVI on the same labeled cells using scIB metrics."""

from __future__ import annotations

import argparse
import json
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd

REPRESENTATIONS = (
    ("PCA", "X_pca", "X_umap_baseline"),
    ("Harmony", "X_harmony", "X_umap_harmony"),
    ("scVI", "X_scvi", "X_umap_scvi"),
)


def compare_integration(input_h5ad: Path, outdir: Path, label_key: str = "cell_type") -> Path:
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    data = ad.read_h5ad(input_h5ad)
    for key in ("batch", label_key):
        if key not in data.obs or data.obs[key].isna().any() or (
            data.obs[key].astype(str).str.strip() == ""
        ).any():
            raise ValueError(f"All cells need an observed value in {key!r}.")
    labels = data.obs[label_key].astype(str).to_numpy()
    batches = data.obs["batch"].astype(str).to_numpy()
    support = pd.crosstab(labels, batches, rownames=[label_key], colnames=["batch"])
    if support.shape[0] < 2 or support.shape[1] < 2:
        raise ValueError("The comparison needs at least two cell labels and two batches.")
    if ((support > 0).sum(axis=1) < 2).any():
        raise ValueError("Each cell label needs cells in at least two batches for batch silhouette.")
    for _, embedding_key, umap_key in REPRESENTATIONS:
        for key in (embedding_key, umap_key):
            if key not in data.obsm:
                raise ValueError(f"Missing {key!r}. Run integration with scVI enabled.")
            matrix = np.asarray(data.obsm[key])
            if matrix.ndim != 2 or not np.isfinite(matrix).all():
                raise ValueError(f"{key!r} must contain finite coordinate rows.")
            if matrix.shape[1] < 1 or (key == umap_key and matrix.shape[1] != 2):
                raise ValueError(f"{key!r} has an invalid number of coordinates.")

    from matplotlib.figure import Figure
    from scib_metrics import ilisi_knn, silhouette_batch, silhouette_label
    from scib_metrics.nearest_neighbors import NeighborsResults
    from sklearn.neighbors import NearestNeighbors

    n_neighbors = min(30, data.n_obs - 1)
    cell_indices = np.arange(data.n_obs)
    scores = []
    for method, embedding_key, _ in REPRESENTATIONS:
        embedding = data.obsm[embedding_key]
        distances, indices = NearestNeighbors(n_neighbors=n_neighbors).fit(embedding).kneighbors()
        # sklearn excludes each query cell here; scIB expects that zero-distance edge.
        neighbors = NeighborsResults(
            indices=np.column_stack((cell_indices, indices)),
            distances=np.column_stack((np.zeros(data.n_obs), distances)),
        )
        scores.append({
            "method": method,
            "batch_silhouette": float(silhouette_batch(embedding, labels, batches)),
            "batch_ilisi": float(ilisi_knn(neighbors, batches)),
            "label_silhouette": float(silhouette_label(embedding, labels)),
        })
    score_table = pd.DataFrame(scores).set_index("method")
    if not np.isfinite(score_table.to_numpy()).all():
        raise ValueError("scIB metrics returned a non-finite score.")

    figure = Figure(figsize=(12, 7), layout="constrained")
    axes = figure.subplots(2, 3)
    for col, (method, _, umap_key) in enumerate(REPRESENTATIONS):
        xy = data.obsm[umap_key]
        for row, (name, groups) in enumerate((("batch", batches), (label_key, labels))):
            axis = axes[row, col]
            for group in sorted(set(groups)):
                points = xy[groups == group]
                axis.scatter(points[:, 0], points[:, 1], s=4, alpha=0.55, label=group)
            axis.set(xticks=[], yticks=[], title=method)
            if col == 0:
                axis.set_ylabel(name)
            if col == len(REPRESENTATIONS) - 1:
                axis.legend(loc="upper left", bbox_to_anchor=(1, 1), markerscale=2)

    outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".comparison-", dir=outdir.parent) as staging:
        artifacts = Path(staging) / "comparison"
        artifacts.mkdir()
        score_table.to_csv(artifacts / "scib_scores.csv")
        support.to_csv(artifacts / "label_batch_counts.csv")
        figure.savefig(artifacts / "umap_comparison.png", dpi=180)
        scores_figure = Figure(figsize=(9, 3.1), layout="constrained")
        for axis, (metric, title) in zip(scores_figure.subplots(1, 3), (
            ("batch_silhouette", "Within-label batch mixing"),
            ("batch_ilisi", "Local batch diversity (iLISI)"),
            ("label_silhouette", "Cell label separation"),
        ), strict=True):
            values = score_table[metric]
            bars = axis.barh(values.index, values, color=["#a4a7ab", "#54758b", "#8c5b47"])
            axis.bar_label(bars, fmt="%.3f", padding=4)
            axis.set(title=title, xlim=(0, 1.27), xticks=[0, 0.5, 1])
            axis.invert_yaxis()
        scores_figure.supxlabel("scIB score · higher indicates more of the property shown")
        for extension in ("pdf", "svg"):
            figure.savefig(artifacts / f"umap_comparison.{extension}", dpi=300)
            scores_figure.savefig(artifacts / f"scib_scores.{extension}", dpi=300)
        with input_h5ad.open("rb") as handle:
            input_sha256 = file_digest(handle, "sha256").hexdigest()
        summary = {
            "scib_metrics": version("scib-metrics"),
            "input_sha256": input_sha256,
            "n_cells": data.n_obs,
            "label_key": label_key,
            "batch_key": "batch",
            "ilisi_nonself_neighbors": n_neighbors,
            "scores": {
                "batch_silhouette": "Mixing of batches within each label; higher is better.",
                "batch_ilisi": "Batch diversity among nearest cells; higher is better.",
                "label_silhouette": "Separation between supplied labels; higher is better.",
            },
        }
        (artifacts / "comparison_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        artifacts.rename(outdir)
    return outdir / "scib_scores.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5ad", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--label-key", default="cell_type")
    try:
        print(compare_integration(**vars(parser.parse_args())))
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
