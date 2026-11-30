import csv
import hashlib
import json

import pandas as pd
import pytest

from scripts.enrich_pathways import enrich_pathways


@pytest.fixture
def pathway_inputs(tmp_path):
    source = tmp_path / "differential_expression.csv"
    with source.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ("gene_id", "stat", "cell_type", "reference_condition", "test_condition", "status")
        )
        for cell in ("variable", "flat"):
            for index in range(40):
                score = 20 - index if cell == "variable" else 1
                writer.writerow((f"G{index:02d}", score, cell, "control", "test", "READY"))
            writer.writerow(("MISSING", "", cell, "control", "test", "READY"))
    gmt = tmp_path / "genes.gmt"
    gmt.write_text(
        "Positive\ttest\tG00\tG01\tG02\tG03\tG04\n"
        "Negative\ttest\tG35\tG36\tG37\tG38\tG39\n"
        "Unmatched\ttest\tMISSING\tABSENT\n",
        encoding="utf-8",
    )
    return source, gmt, hashlib.sha256(gmt.read_bytes()).hexdigest()


def test_signed_enrichment_is_reproducible(pathway_inputs, tmp_path):
    pytest.importorskip("gseapy")
    output = enrich_pathways(
        *pathway_inputs, "synthetic/v1", tmp_path / "run", min_size=3, permutations=99
    )
    rerun = enrich_pathways(
        *pathway_inputs, "synthetic/v1", tmp_path / "repeat", min_size=3, permutations=99
    )
    assert output.read_bytes() == rerun.read_bytes()
    scores = pd.read_csv(output).set_index("pathway")
    assert list(scores["cell_type"]) == ["variable", "variable"]
    assert scores.loc["Positive", "normalized_enrichment_score"] > 0
    assert scores.loc["Negative", "normalized_enrichment_score"] < 0
    assert scores["matched_genes"].eq(5).all()
    assert scores["fdr_q_value"].between(0, 1).all()
    summary = json.loads((output.parent / "pathway_summary.json").read_text(encoding="utf-8"))
    assert summary["gmt_sha256"] == pathway_inputs[2]
    assert [row["status"] for row in summary["cell_types"]] == [
        "INSUFFICIENT_RANK_VARIATION", "READY"
    ]


def test_pathways_reject_changed_reference_before_publishing(pathway_inputs, tmp_path):
    source, gmt, _ = pathway_inputs
    with pytest.raises(ValueError, match="Reference SHA-256 mismatch"):
        enrich_pathways(source, gmt, "0" * 64, "synthetic/v1", tmp_path / "run")
    assert not (tmp_path / "run").exists()
