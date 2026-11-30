"""Cluster a filtered H5AD cohort and retain the original count layer."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import anndata as ad
import numpy as np
from sklearn.metrics import adjusted_rand_score

from scripts.pseudobulk import _validate_counts, load_samplesheet

LEIDEN_ITERATIONS = 100


def load_cohort(samplesheet: Path) -> ad.AnnData:
    samples = load_samplesheet(samplesheet, samplesheet.parent)
    objects = []
    features = None
    for sample in samples:
        data = ad.read_h5ad(samplesheet.parent / sample.input_name)
        if not data.obs_names.is_unique or not data.var_names.is_unique:
            raise ValueError(f"Duplicate barcodes or feature IDs in {sample.sample_id!r}.")
        if "counts" not in data.layers:
            raise ValueError(f"Sample {sample.sample_id!r} needs layers['counts'].")
        if features is None:
            features = data.var_names
        if set(data.var_names) != set(features):
            raise ValueError(f"Sample {sample.sample_id!r} has a different feature-ID set.")
        data = data[:, features]
        counts = _validate_counts(data.layers["counts"], sample.sample_id, "counts")
        if np.any(np.asarray(counts.sum(axis=1)).ravel() == 0):
            raise ValueError(
                f"Sample {sample.sample_id!r} contains zero-count cells. Run cell QC first."
            )
        obs = data.obs.copy()
        obs["barcode"] = data.obs_names
        for field in ("sample_id", "donor_id", "condition", "batch"):
            obs[field] = getattr(sample, field)
        objects.append(ad.AnnData(counts, obs=obs, var=data.var.copy()))
    cohort = ad.concat(
        objects, keys=[sample.sample_id for sample in samples], index_unique="|", merge="first"
    )
    if not cohort.obs_names.is_unique:
        raise ValueError("Combined cell IDs are ambiguous. Inspect the sample IDs and barcodes.")
    cohort.layers["counts"] = cohort.X
    return cohort


def cluster_cells(
    samplesheet: Path,
    outdir: Path,
    *,
    backend: str = "cpu",
    seed: int = 0,
    n_genes: int = 2000,
    n_pcs: int = 30,
    n_neighbors: int = 15,
    resolution: float = 1.0,
    umap: bool = False,
) -> Path:
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    if backend not in {"cpu", "gpu"}:
        raise ValueError("backend must be cpu or gpu.")
    if min(n_genes, n_pcs) < 1 or n_neighbors < 2 or not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("Use positive n_genes, n_pcs, and resolution, and at least two neighbors.")

    import scanpy as sc

    cohort = load_cohort(samplesheet)
    if cohort.n_obs <= n_neighbors or min(cohort.n_obs, cohort.n_vars, n_genes) <= n_pcs:
        raise ValueError(
            "The cohort needs more cells than neighbors and more cells and genes than PCs."
        )
    cohort.X = cohort.X.astype(np.float32)
    device = None
    versions = {"scanpy": version("scanpy")}
    if backend == "gpu":
        import cupy as cp
        import rapids_singlecell as rsc

        device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"].decode()
        versions["rapids-singlecell"] = version("rapids-singlecell")
        versions["cupy"] = version("cupy-cuda12x")
        start = perf_counter()
        rsc.get.anndata_to_GPU(cohort)
        rsc.pp.normalize_total(cohort, target_sum=1e4)
        rsc.pp.log1p(cohort)
        rsc.pp.highly_variable_genes(cohort, n_top_genes=n_genes, flavor="seurat")
        rsc.pp.pca(cohort, n_comps=n_pcs, mask_var="highly_variable", rng=seed)
        rsc.pp.neighbors(
            cohort, n_neighbors=n_neighbors, use_rep="X_pca", algorithm="brute", rng=seed
        )
        rsc.tl.leiden(cohort, resolution=resolution, rng=seed, n_iterations=LEIDEN_ITERATIONS)
        if umap:
            rsc.tl.umap(cohort, rng=seed)
        rsc.get.anndata_to_CPU(cohort)
        cp.cuda.Device().synchronize()
    else:
        start = perf_counter()
        sc.pp.normalize_total(cohort, target_sum=1e4)
        sc.pp.log1p(cohort)
        sc.pp.highly_variable_genes(cohort, n_top_genes=n_genes, flavor="seurat")
        sc.pp.pca(cohort, n_comps=n_pcs, mask_var="highly_variable", random_state=seed)
        sc.pp.neighbors(cohort, n_neighbors=n_neighbors, use_rep="X_pca", transformer="sklearn")
        sc.tl.leiden(
            cohort,
            resolution=resolution,
            random_state=seed,
            flavor="igraph",
            directed=False,
            n_iterations=LEIDEN_ITERATIONS,
        )
        if umap:
            sc.tl.umap(cohort, random_state=seed)

    elapsed = perf_counter() - start
    summary = {
        "backend": backend,
        "device": device,
        "versions": versions,
        "seed": seed,
        "n_cells": cohort.n_obs,
        "n_features": cohort.n_vars,
        "n_clusters": cohort.obs.leiden.nunique(),
        "n_genes_requested": n_genes,
        "n_genes_selected": int(cohort.var.highly_variable.sum()),
        "n_pcs": n_pcs,
        "n_neighbors": n_neighbors,
        "resolution": resolution,
        "leiden_iterations": LEIDEN_ITERATIONS,
        "umap": umap,
        "analysis_seconds": elapsed,
    }
    if "cell_type" in cohort.obs:
        labeled = cohort.obs.cell_type.notna() & cohort.obs.cell_type.astype(str).str.strip().ne("")
        if labeled.any():
            summary["reference_label_ari"] = adjusted_rand_score(
                cohort.obs.loc[labeled, "cell_type"], cohort.obs.loc[labeled, "leiden"]
            )
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{outdir.name}-", dir=outdir.parent) as staging:
        output = Path(staging) / "output"
        output.mkdir()
        cohort.write_h5ad(output / "clustered.h5ad")
        columns = ["sample_id", "barcode", "leiden"]
        if "cell_type" in cohort.obs:
            columns.append("cell_type")
        cohort.obs[columns].to_csv(output / "clusters.csv", index_label="cell_id")
        (output / "cluster_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        output.rename(outdir)
    return outdir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samplesheet", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-genes", type=int, default=2000)
    parser.add_argument("--n-pcs", type=int, default=30)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--umap", action="store_true", help="Also compute two-dimensional UMAP.")
    try:
        print(cluster_cells(**vars(parser.parse_args())))
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
