"""Audit the analyzed samples and compute Harmony and optional scVI embeddings."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.audit_batch_design import audit_sample_metadata
from scripts.cluster_cells import load_cohort


def integrate_harmony(
    samplesheet: Path,
    outdir: Path,
    *,
    n_pcs: int = 30,
    n_genes: int = 2000,
    n_neighbors: int = 15,
    seed: int = 0,
    scvi_epochs: int | None = None,
) -> Path:
    if min(n_pcs, n_genes) < 1 or n_neighbors < 2:
        raise ValueError("Use positive n_pcs and n_genes and at least two neighbors.")
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    if scvi_epochs is not None and scvi_epochs < 1:
        raise ValueError("Use at least one scVI training epoch.")
    data = load_cohort(samplesheet)
    metadata = data.obs[["sample_id", "donor_id", "batch", "condition"]].drop_duplicates()
    outdir.mkdir(parents=True)
    audit = audit_sample_metadata(metadata, outdir)
    if audit["status"] != "FULL_RANK":
        raise ValueError(f"{audit['status']}: {audit['reason']}")
    if data.n_obs <= n_neighbors or min(data.n_obs, data.n_vars, n_genes) <= n_pcs:
        raise ValueError("Need more cells than neighbors and more cells and features than PCs.")

    import harmonypy
    import scanpy as sc

    data.X = data.X.astype(np.float32)
    sc.pp.normalize_total(data, target_sum=10_000)
    sc.pp.log1p(data)
    sc.pp.highly_variable_genes(data, n_top_genes=n_genes, flavor="seurat")
    if int(data.var["highly_variable"].sum()) <= n_pcs:
        raise ValueError("Too few highly variable genes for the requested PCA dimensions.")
    sc.pp.pca(data, n_comps=n_pcs, mask_var="highly_variable", random_state=seed)
    pca = data.obsm["X_pca"]
    fitted = harmonypy.run_harmony(
        pca,
        data.obs,
        "batch",
        random_state=seed,
        ncores=1,
        nclust=max(2, min(100, round(data.n_obs / 30))),
        verbose=False,
    )
    corrected = np.asarray(fitted.Z_corr, dtype=np.float32)
    if corrected.shape != pca.shape or not np.isfinite(corrected).all():
        raise ValueError("Harmony returned an invalid cell-by-component embedding.")
    data.obsm["X_harmony"] = corrected

    representations = [("X_pca", "baseline"), ("X_harmony", "harmony")]
    if scvi_epochs is not None:
        import scvi

        # The model sees the same genes as PCA, with their original integer counts.
        model_data = data[:, data.var["highly_variable"]].copy()
        model_data.X = model_data.layers["counts"]
        scvi.settings.seed = seed
        scvi.model.SCVI.setup_anndata(model_data, batch_key="batch")
        model = scvi.model.SCVI(model_data, n_latent=n_pcs)
        model.train(
            max_epochs=scvi_epochs,
            accelerator="cpu",
            devices=1,
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
        )
        latent = model.get_latent_representation()
        if latent.shape != pca.shape or not np.isfinite(latent).all():
            raise ValueError("scVI returned an invalid cell-by-component embedding.")
        data.obsm["X_scvi"] = latent
        representations.append(("X_scvi", "scvi"))

    for representation, key in representations:
        sc.pp.neighbors(
            data, n_neighbors=n_neighbors, use_rep=representation, random_state=seed, key_added=key
        )
        sc.tl.umap(data, neighbors_key=key, random_state=seed, key_added=f"X_umap_{key}")

    data.uns["batch_integration"] = {
        "method": "Harmony",
        "harmonypy": version("harmonypy"),
        "scanpy": version("scanpy"),
        "batch_key": "batch",
        "seed": seed,
        "n_pcs": n_pcs,
        "n_genes_requested": n_genes,
        "n_genes_selected": int(data.var["highly_variable"].sum()),
        "n_neighbors": n_neighbors,
    }
    if scvi_epochs is not None:
        data.uns["batch_integration"]["scvi"] = {
            "scvi_tools": version("scvi-tools"),
            "torch": version("torch"),
            "accelerator": "cpu",
            "epochs": scvi_epochs,
        }
    with TemporaryDirectory(prefix=".integration-", dir=outdir) as staging:
        artifacts = Path(staging) / "integration"
        artifacts.mkdir()
        data.write_h5ad(artifacts / "integrated.h5ad")
        summary = {
            **data.uns["batch_integration"],
            "n_cells": data.n_obs,
            "n_batches": len(audit["batches"]),
        }
        (artifacts / "integration_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        artifacts.rename(outdir / "integration")
    return outdir / "integration" / "integrated.h5ad"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samplesheet", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--n-pcs", type=int, default=30)
    parser.add_argument("--n-genes", type=int, default=2000)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scvi-epochs", type=int, help="Also train scVI on CPU for this many epochs.")
    try:
        print(integrate_harmony(**vars(parser.parse_args())))
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
