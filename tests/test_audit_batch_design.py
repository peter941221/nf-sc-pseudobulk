import pandas as pd
import pytest

from scripts.audit_batch_design import audit_batch_design


@pytest.mark.parametrize(
    ("mode", "status", "rank"),
    [
        ("balanced", "FULL_RANK", 3),
        ("confounded", "CONFOUNDED", 2),
        ("unreported", "BATCH_UNREPORTED", None),
        ("single_batch", "SINGLE_BATCH", None),
    ],
)
def test_batch_audit_counts_donors_and_detects_confounded_design(
    cohort_factory, write_samplesheet, tmp_path, mode, status, rank
):
    sheet, rows = cohort_factory(tmp_path, confounded_batch=mode == "confounded")
    if mode in {"unreported", "single_batch"}:
        for row in rows:
            row["batch"] = "not_reported" if mode == "unreported" else "batch_a"
        write_samplesheet(sheet, rows)

    output = tmp_path / "audit"
    summary = audit_batch_design(sheet, output)

    assert summary["status"] == status
    assert summary["sample_design_rank"] == rank
    assert summary["n_donors"] == 6
    counts = pd.read_csv(output / "batch_design_counts.csv")
    assert counts["n_samples"].sum() == 6
    assert counts["n_donors"].tolist() == counts["n_samples"].tolist()
    if mode == "confounded":
        assert sorted(counts["n_samples"]) == [0, 0, 3, 3]
