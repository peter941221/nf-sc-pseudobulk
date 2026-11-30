import json

import anndata as ad
import numpy as np
import pytest

from scripts.cluster_cells import load_cohort
from scripts.integrate_cells import integrate_harmony


@pytest.mark.parametrize("empty_cross_batch_sample", [False, True])
@pytest.mark.parametrize("scvi_epochs", [None, 1])
def test_integration_rejects_confounded_input_before_publishing(
    cohort_factory, write_samplesheet, tmp_path, empty_cross_batch_sample, scvi_epochs
):
    sheet, rows = cohort_factory(tmp_path, confounded_batch=True)
    if empty_cross_batch_sample:
        rows[0]["batch"] = "batch_b"
        write_samplesheet(sheet, rows)
        path = tmp_path / rows[0]["input"]
        ad.read_h5ad(path)[:0].copy().write_h5ad(path)
    output = tmp_path / "result"
    with pytest.raises(ValueError, match="CONFOUNDED"):
        integrate_harmony(sheet, output, scvi_epochs=scvi_epochs)
    counts = json.loads((output / "batch_design.json").read_text(encoding="utf-8"))
    assert counts["status"] == "CONFOUNDED"
    assert counts["n_samples"] == 6 - empty_cross_batch_sample
    assert not (output / "integration").exists()


@pytest.mark.parametrize("scvi_epochs", [None, 1])
def test_integration_preserves_integer_counts_and_emits_umaps(cohort_factory, tmp_path, scvi_epochs):
    pytest.importorskip("harmonypy")
    pytest.importorskip("scanpy")
    if scvi_epochs is not None:
        pytest.importorskip("scvi")
    sheet, _ = cohort_factory(tmp_path, variable_counts=True)
    source = load_cohort(sheet)
    result = integrate_harmony(
        sheet, tmp_path / "result", n_genes=4, n_pcs=2, n_neighbors=8, scvi_epochs=scvi_epochs
    )
    data = ad.read_h5ad(result)
    assert data.obs_names.equals(source.obs_names)
    assert data.var_names.equals(source.var_names)
    assert (data.layers["counts"] != source.layers["counts"]).nnz == 0
    assert data.layers["counts"].dtype.kind == "i"
    for key in ("X_pca", "X_harmony", "X_umap_baseline", "X_umap_harmony"):
        assert data.obsm[key].shape == (data.n_obs, 2)
        assert np.isfinite(data.obsm[key]).all()
    if scvi_epochs is not None:
        for key in ("X_scvi", "X_umap_scvi"):
            assert data.obsm[key].shape == (data.n_obs, 2)
            assert np.isfinite(data.obsm[key]).all()
        assert data.uns["batch_integration"]["scvi"]["epochs"] == scvi_epochs
