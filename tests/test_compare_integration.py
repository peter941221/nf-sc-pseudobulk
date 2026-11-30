import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scripts.compare_integration import REPRESENTATIONS, compare_integration


@pytest.fixture
def labeled_cells():
    obs = pd.DataFrame({
        "batch": ["a", "a", "b", "b"] * 2,
        "cell_type": ["B"] * 4 + ["T"] * 4,
    }, index=[f"cell_{i}" for i in range(8)])
    data = ad.AnnData(np.zeros((8, 1)), obs=obs)
    baseline = np.array([
        [0, 0], [0, 1], [4, 0], [4, 1],
        [0, 10], [0, 11], [4, 10], [4, 11],
    ], dtype=np.float32)
    corrected = baseline.copy()
    corrected[:, 0] /= 20
    for name, embedding_key, umap_key in REPRESENTATIONS:
        embedding = baseline if name == "PCA" else corrected
        data.obsm[embedding_key] = embedding
        data.obsm[umap_key] = embedding
    return data


def test_compare_publishes_scores_and_umap(labeled_cells, tmp_path):
    pytest.importorskip("scib_metrics")
    source = tmp_path / "input.h5ad"
    labeled_cells.write_h5ad(source)
    path = compare_integration(source, tmp_path / "comparison")
    scores = pd.read_csv(path).set_index("method")
    assert list(scores.index) == ["PCA", "Harmony", "scVI"]
    for score in ("batch_silhouette", "label_silhouette"):
        assert scores.loc["Harmony", score] > scores.loc["PCA", score]
    assert scores["batch_ilisi"].between(0, 1).all()
    assert scores.loc["scVI"].equals(scores.loc["Harmony"])
    assert (path.parent / "umap_comparison.png").stat().st_size > 0
    for stem in ("umap_comparison", "scib_scores"):
        assert (path.parent / f"{stem}.pdf").read_bytes().startswith(b"%PDF")
        assert "<svg" in (path.parent / f"{stem}.svg").read_text(encoding="utf-8")


def test_compare_rejects_labels_unique_to_one_batch(labeled_cells, tmp_path):
    labeled_cells.obs.loc[labeled_cells.obs["cell_type"] == "T", "batch"] = "a"
    source = tmp_path / "input.h5ad"
    labeled_cells.write_h5ad(source)
    outdir = tmp_path / "comparison"
    with pytest.raises(ValueError, match="Each cell label"):
        compare_integration(source, outdir)
    assert not outdir.exists()
