import json
from hashlib import sha256

import pytest

from scripts.plot_expression import plot_expression


@pytest.fixture
def report(tmp_path):
    source = tmp_path / "sources"
    source.mkdir()
    genes = source / "differential_expression.csv"
    genes.write_text(
        "cell_type,gene_id,status,reference_condition,test_condition,log2FoldChange,padj\n"
        "T cells,001,READY,ctrl,stim,2,0\n"
        "T cells,002,READY,ctrl,stim,-3,0.001\n"
        "T cells,003,READY,ctrl,stim,0.2,0.9\n"
        "T cells,004,READY,ctrl,stim,0.3,\n"
        "Skipped,,INSUFFICIENT,ctrl,stim,,\n",
        encoding="utf-8",
    )
    pathways = source / "pathway_enrichment.csv"
    pathways.write_text(
        "cell_type,pathway,normalized_enrichment_score,fdr_q_value\n"
        "T cells,Lower priority pathway,3,0.04\n"
        "T cells,Higher priority pathway,-2,0.02\n",
        encoding="utf-8",
    )
    (source / "pathway_summary.json").write_text(
        json.dumps({"differential_expression_sha256": sha256(genes.read_bytes()).hexdigest()}),
        encoding="utf-8",
    )
    hashes = {path.name: sha256(path.read_bytes()).hexdigest() for path in source.iterdir()}
    (tmp_path / "report_manifest.json").write_text(
        json.dumps({"source_sha256": hashes}), encoding="utf-8",
    )
    return tmp_path, pathways


def test_plot_expression_preserves_contrast_and_selects_pathways(report):
    folder, _ = report
    manifest_path = plot_expression(folder, folder / "figures", top=1)
    manifest = json.loads(manifest_path.read_text("utf-8"))
    assert manifest["contrast"] == {"reference_condition": "ctrl", "test_condition": "stim"}
    assert manifest["cell_types"] == [{
        "cell_type": "T cells",
        "volcano": ["001_volcano.pdf", "001_volcano.svg"],
        "pathways": ["001_pathways.pdf", "001_pathways.svg"],
    }]
    assert (manifest_path.parent / "001_volcano.pdf").read_bytes().startswith(b"%PDF")
    volcano = (manifest_path.parent / "001_volcano.svg").read_text("utf-8")
    assert "3 genes plotted of 4 fitted | 1 values shown at 300" in volcano
    assert "Lower in test (1)" in volcano
    assert "Higher in test (1)" in volcano
    pathways = (manifest_path.parent / "001_pathways.svg").read_text("utf-8")
    assert "Higher priority pathway" in pathways
    assert "Lower priority pathway" not in pathways


def test_plot_expression_rejects_changed_evidence(report):
    folder, pathways = report
    with pathways.open("a", encoding="utf-8") as handle:
        handle.write("T cells,Changed pathway,1,0\n")
    output = folder / "figures"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        plot_expression(folder, output)
    assert not output.exists()
