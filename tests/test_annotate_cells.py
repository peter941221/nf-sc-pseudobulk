import hashlib
import sys
from types import SimpleNamespace

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scripts import annotate_cells as module


def test_annotation_preserves_counts_reference_labels_and_cell_order(
    tmp_path, sample_factory, monkeypatch
):
    pytest.importorskip("scanpy")
    source = sample_factory(tmp_path, "sample", "donor", "control", "batch")
    original = ad.read_h5ad(source)
    model = tmp_path / "model.pkl"
    model.write_bytes(b"model placeholder")
    digest = hashlib.sha256(model.read_bytes()).hexdigest()

    def predict(query, *, model, majority_voting):
        assert not majority_voting
        np.testing.assert_allclose(np.expm1(query.X).sum(axis=1), 10000, rtol=1e-5)
        index = query.obs_names[::-1]
        labels = pd.DataFrame({"predicted_labels": "B"}, index=index)
        scores = pd.DataFrame({"B": 0.9}, index=index)
        scores.loc[query.obs_names[0], "B"] = 0.4
        return SimpleNamespace(predicted_labels=labels, probability_matrix=scores)

    classifier = SimpleNamespace(features=original.var_names, description={"version": "test"})
    fake = SimpleNamespace(
        models=SimpleNamespace(Model=SimpleNamespace(load=lambda _: classifier)), annotate=predict
    )
    monkeypatch.setitem(sys.modules, "celltypist", fake)
    monkeypatch.setattr(module, "version", lambda name: "test")
    output = module.annotate_cells(source, model, digest, tmp_path / "annotated")

    data = ad.read_h5ad(output / "annotated.h5ad")
    assert data.obs_names.equals(original.obs_names)
    assert data.obs.cell_type.equals(original.obs.cell_type)
    assert (data.layers["counts"] != original.layers["counts"]).nnz == 0
    assert data.obs.annotation_low_confidence.tolist() == [True, *([False] * (data.n_obs - 1))]
    assert (output / "reference_vs_prediction.csv").is_file()


def test_annotation_rejects_unexpected_model_checksum(tmp_path):
    model = tmp_path / "model.pkl"
    model.write_bytes(b"unexpected model")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        module.annotate_cells(tmp_path / "input.h5ad", model, "0" * 64, tmp_path / "output")
