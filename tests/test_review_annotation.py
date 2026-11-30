import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from scripts.review_annotation import review_annotation


def test_annotation_review_uses_full_count_totals_and_preserves_strata(tmp_path):
    obs = pd.DataFrame(
        {
            "cell_type": ["T", "T", "NK"],
            "predicted_cell_type": ["T", "NK", "NK"],
            "donor_id": ["A", "B", "B"],
            "condition": ["control", "case", "case"],
            "annotation_score": [0.9, 0.4, 0.8],
            "annotation_low_confidence": [False, True, False],
        },
        index=["a", "b", "c"],
    )
    counts = csr_matrix([[1, 9], [0, 5], [3, 7]])
    data = ad.AnnData(counts.copy(), obs=obs, var=pd.DataFrame(index=["marker", "other"]))
    data.layers["counts"] = counts
    path = tmp_path / "input.h5ad"
    data.write_h5ad(path)

    destination = tmp_path / "review"
    review_annotation(path, destination, ["marker"])

    summary = pd.read_csv(destination / "marker_expression.csv").set_index("cell_type")
    assert summary.loc["T", "detected_fraction"] == 0.5
    np.testing.assert_allclose(summary.loc["T", "mean_log1p_cp10k"], np.log1p(1000) / 2)
    detailed = pd.read_csv(destination / "marker_expression_stratified.csv")
    assert len(detailed) == 3
    disagreement = detailed.query('cell_type == "T" and predicted_cell_type == "NK"').iloc[0]
    assert (disagreement.donor_id, disagreement.condition, disagreement.detected_fraction) == (
        "B",
        "case",
        0,
    )
    for filename in ("annotation_scores.svg", "marker_dotplot.svg"):
        assert "<svg" in (destination / filename).read_text(encoding="utf-8")
    assert (destination / "marker_dotplot.pdf").read_bytes().startswith(b"%PDF")
