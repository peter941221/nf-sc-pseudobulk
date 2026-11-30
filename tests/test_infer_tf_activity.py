import hashlib
import json

import pandas as pd
import pytest

from scripts.infer_tf_activity import infer_tf_activity, parse_network


def test_tf_activity_tracks_signed_network_and_target_overlap(tmp_path):
    pytest.importorskip("decoupler")
    source = tmp_path / "differential_expression.csv"
    header = "gene_id,stat,cell_type,reference_condition,test_condition,status\n"
    rows = [
        f"G{i:02d},{score},test cells,control,stim,READY"
        for i, score in enumerate([8, 7, 5, -9, -6, -4, 4, 0, -1, 0, 0, 1] + [0] * 200)
    ]
    source.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    network = tmp_path / "network.csv"
    edges = []
    for name, direction in (("positive", 1), ("negative", -1)):
        for i in range(6):
            edges.append(f"{name},G{i:02d},{direction if i < 3 else -direction}")
    edges.append("too_few,G00,1")
    network.write_text("source,target,weight\n" + "\n".join(edges), encoding="utf-8")
    digest = hashlib.sha256(network.read_bytes()).hexdigest()

    output = infer_tf_activity(source, network, digest, "synthetic/v1", tmp_path / "activity")
    table = pd.read_csv(output).set_index("regulator")
    assert set(table.index) == {"positive", "negative"}
    assert table.loc["positive", "activity_score"] > 0
    assert table.loc["negative", "activity_score"] < 0
    assert table["matched_targets"].eq(6).all()
    assert table["adjusted_p_value"].gt(0).all()
    assert table["adjusted_p_value"].lt(1e-45).all()
    summary = json.loads((output.parent / "tf_activity_summary.json").read_text(encoding="utf-8"))
    assert summary["network_sha256"] == digest
    assert summary["cell_types"][0]["ranked_genes"] == 212


def test_regulator_network_rejects_duplicate_edges():
    with pytest.raises(ValueError, match="duplicate source-target"):
        parse_network(b"source,target,weight\nTF1,G01,1\nTF1,G01,-1\n")
