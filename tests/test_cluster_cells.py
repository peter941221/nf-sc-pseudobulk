import json

import anndata as ad
import numpy as np
import pytest
from scipy.sparse import vstack

from scripts.cluster_cells import cluster_cells
from scripts.pseudobulk import load_samplesheet


def test_cpu_clustering_preserves_cells_and_counts(cohort_factory, tmp_path):
    pytest.importorskip("scanpy")
    pytest.importorskip("igraph")
    samplesheet, _ = cohort_factory(tmp_path, variable_counts=True)
    samples = load_samplesheet(samplesheet, tmp_path)
    inputs = [ad.read_h5ad(tmp_path / sample.input_name) for sample in samples]

    output = tmp_path / "clustered"
    cluster_cells(samplesheet, output, n_genes=4, n_pcs=2, n_neighbors=8, umap=True)

    data = ad.read_h5ad(output / "clustered.h5ad")
    assert list(data.obs_names) == [
        f"{barcode}|{sample.sample_id}"
        for sample, source in zip(samples, inputs, strict=True)
        for barcode in source.obs_names
    ]
    assert (
        data.layers["counts"] != vstack([source.layers["counts"] for source in inputs])
    ).nnz == 0
    assert data.obs["leiden"].notna().all()
    assert data.obsm["X_pca"].shape == (data.n_obs, 2)
    assert data.obsm["X_umap"].shape == (data.n_obs, 2)
    assert np.isfinite(data.obsm["X_umap"]).all()
    summary = json.loads((output / "cluster_summary.json").read_text(encoding="utf-8"))
    assert summary["seed"] == 0
    assert summary["n_cells"] == data.n_obs
    assert summary["n_clusters"] == data.obs.leiden.nunique()
    assert summary["umap"] is True
