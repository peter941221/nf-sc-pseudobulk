import json
from hashlib import sha256

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.io import mmwrite

from scripts.assemble_processed import assemble_processed


@pytest.fixture
def artifacts(tmp_path):
    annotation, qc, analysis = (tmp_path / name for name in ("annotation", "qc", "analysis"))
    for folder in (annotation, qc, analysis):
        folder.mkdir()
    counts = sparse.csr_matrix([[1, 2], [3, 4]])
    data = ad.AnnData(
        counts.astype(float),
        obs=pd.DataFrame({
            "sample_id": ["001", "001"], "barcode": ["01", "02"], "donor_id": ["d", "d"],
            "batch": ["b", "b"], "condition": ["ctrl", "ctrl"], "cell_type": ["T", "T"],
            "predicted_cell_type": ["T", "B"], "annotation_score": [0.81, 0.37],
            "annotation_low_confidence": [False, True],
        }, index=["a", "b"]),
        var=pd.DataFrame(index=["geneB", "geneA"]),
    )
    data.layers["counts"] = counts
    data.obsm["X_scvi"] = np.array([[0.1], [-0.3]])
    data.uns["batch_integration"] = {"scvi": {"epochs": 50}}
    data.write_h5ad(annotation / "annotated.h5ad")
    (annotation / "annotation_summary.json").write_text(
        json.dumps({"min_score": 0.5, "cells": 2, "low_confidence_cells": 1}), encoding="utf-8",
    )
    (qc / "cell_qc.csv").write_text(
        "sample_id,barcode,total_counts,detected_genes,pct_mito,retained,reason,predicted_doublet\n"
        "001,02,7,2,,True,,\n"
        "001,03,0,0,,False,ZERO_COUNTS,\n"
        "001,01,3,2,,True,,False\n",
        encoding="utf-8",
    )
    (qc / "cell_qc_summary.csv").write_text(
        "sample_id,cells_before,cells_retained\n001,3,2\n", encoding="utf-8",
    )
    (analysis / "pseudobulk_features.tsv").write_text("gene_id\ngeneA\ngeneB\n", encoding="utf-8")
    (analysis / "batch_condition.csv").write_text(
        "condition,batch,n_samples\nctrl,b,1\n", encoding="utf-8",
    )
    (analysis / "pseudobulk_samples.tsv").write_text(
        "pseudobulk_id\tdonor_id\tcondition\tcell_type\tn_cells\tbatch\tsample_ids\tbatches\n"
        "PB000001\td\tctrl\tT\t2\tb\t001\tb\n",
        encoding="utf-8",
    )
    (analysis / "run_summary.json").write_text(
        json.dumps({"raw_layer": "counts", "pseudobulk_count": 1, "min_cells_per_sample": 2,
                    "min_donors_per_condition": 1}),
        encoding="utf-8",
    )
    mmwrite(analysis / "pseudobulk_counts.mtx", sparse.coo_matrix([[6], [4]]))
    return annotation, qc, analysis


def test_processed_round_trip(tmp_path, artifacts):
    path = assemble_processed(*artifacts, outdir=tmp_path / "assembled")
    data = ad.read_h5ad(path)
    assert np.array_equal(data.layers["counts"].toarray(), [[1, 2], [3, 4]])
    assert np.array_equal(data.obsm["X_scvi"], [[0.1], [-0.3]])
    assert list(data.obs["cell_type"]) == ["T", "T"]
    assert list(data.obs["predicted_cell_type"]) == ["T", "B"]
    assert list(data.obs["qc_total_counts"]) == [3, 7]
    assert not data.obs["qc_predicted_doublet"].iloc[0]
    assert pd.isna(data.obs["qc_predicted_doublet"].iloc[1])
    pseudobulk = data.uns["pseudobulk"]
    assert list(pseudobulk["feature_ids"]) == ["geneA", "geneB"]
    assert list(pseudobulk["columns"]["sample_ids"]) == ["001"]
    assert np.array_equal(pseudobulk["counts"].toarray(), [[6], [4]])
    manifest = json.loads(path.with_name("processed_manifest.json").read_text("utf-8"))
    assert manifest["processed_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert manifest["source_sha256"] == json.loads(
        data.uns["processed_provenance_json"]
    )["source_sha256"]


def test_processed_rejects_unrelated_pseudobulk_matrix(tmp_path, artifacts):
    mmwrite(artifacts[2] / "pseudobulk_counts.mtx", sparse.coo_matrix([[4], [6]]))
    outdir = tmp_path / "assembled"
    with pytest.raises(ValueError, match="counts or cell totals disagree"):
        assemble_processed(*artifacts, outdir=outdir)
    assert not outdir.exists()
