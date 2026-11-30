import hashlib
import json
from pathlib import Path

import pytest

openpyxl = pytest.importorskip("openpyxl")

from scripts.export_workbook import export_workbook


@pytest.fixture
def evidence(tmp_path: Path):
    source = tmp_path / "sources"
    source.mkdir()
    de = source / "differential_expression.csv"
    de.write_text(
        "gene_id,log2FoldChange,padj,pvalue,baseMean,lfcSE,stat,n_samples,n_donors_reference,"
        "n_donors_test,design,status,cell_type,reference_condition,test_condition\n"
        "001,1.2,1e-250,1e-251,38,0.1,12,8,4,4,~ condition,READY,A/B,ctrl,stim\n"
        "=OTHER,-0.7,,,3,0.2,-3.5,8,4,4,~ condition,READY,A:B,ctrl,stim\n",
        encoding="utf-8",
    )
    digest = hashlib.sha256(de.read_bytes()).hexdigest()
    (source / "pathway_enrichment.csv").write_text(
        "cell_type,pathway,matched_genes,enrichment_score,normalized_enrichment_score,"
        "nominal_p_value,fdr_q_value,leading_edge_genes\n"
        "A/B,A pathway,3,1,2,0.01,0.02,001\n",
        encoding="utf-8",
    )
    (source / "pathway_summary.json").write_text(
        json.dumps({"differential_expression_sha256": digest, "library_version": "fixture",
                    "multiple_testing": "within type"}),
        encoding="utf-8",
    )
    (tmp_path / "report_manifest.json").write_text(
        json.dumps({"source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source.iterdir()
        }}), encoding="utf-8"
    )
    hgnc = tmp_path / "hgnc.tsv"
    hgnc.write_text(
        "symbol\thgnc_id\tname\tgene_group\tlocus_type\tstatus\n"
        "001\tHGNC:1\tExample gene\tExample family\tgene\tApproved\n",
        encoding="utf-8",
    )
    return de, hgnc, hashlib.sha256(hgnc.read_bytes()).hexdigest()


def test_workbook_preserves_numbers_identifiers_and_missing_annotations(tmp_path, evidence):
    _, hgnc, digest = evidence
    path = export_workbook(tmp_path, hgnc, digest, tmp_path / "results.xlsx")
    book = openpyxl.load_workbook(path)
    try:
        assert book.sheetnames == ["Read me", "A_B", "A_B 001", "Pathways"]
        assert book["A_B"]["A2"].value == "001"
        assert book["A_B"]["C2"].value == 1e-250
        assert book["A_B"]["L2"].value == "HGNC:1"
        assert book["A_B"]["K2"].alignment.wrap_text
        assert book["A_B"]["O2"].alignment.wrap_text
        assert book["A_B 001"]["A2"].value == "=OTHER"
        assert book["A_B 001"]["A2"].data_type == "s"
        assert book["A_B 001"]["L2"].value is None
        assert book["Pathways"]["C2"].value == 3
        assert book["Pathways"]["B2"].alignment.wrap_text
        assert book["Pathways"]["H2"].value == "001"
        assert book["Pathways"].auto_filter.ref == "A1:H2"
        assert book["A_B"].freeze_panes == "B2"
    finally:
        book.close()


def test_workbook_rejects_changed_report_input(tmp_path, evidence):
    de, hgnc, digest = evidence
    de.write_bytes(de.read_bytes() + b"\n")
    path = tmp_path / "results.xlsx"
    with pytest.raises(ValueError, match="does not match the scientific report manifest"):
        export_workbook(tmp_path, hgnc, digest, path)
    assert not path.exists()
