import json
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

from scripts.pseudobulk import run_analysis
from scripts.scientific_report import (
    _composition,
    _copy_interpretation,
    _quality,
    render_scientific_report,
)


def test_composition_weights_donors_equally(tmp_path):
    counts = pd.DataFrame(
        [("test", "A", "B cells", 10), ("test", "B", "T cells", 90)],
        columns=["condition", "donor_id", "cell_type", "n_cells"],
    )
    overview = _composition(counts, tmp_path)
    assert "test (n=2)" in overview
    assert "| B cells | 50.0% |" in overview
    assert "| T cells | 50.0% |" in overview
    assert (tmp_path / "cell_composition.svg").is_file()


def test_mismatched_interpretation_is_rejected(tmp_path):
    (tmp_path / "summary.json").write_text(
        json.dumps({"differential_expression_sha256": "stale"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not match"):
        _copy_interpretation(tmp_path, tmp_path / "out", "results.csv", "summary.json", "current")
    assert not (tmp_path / "out").exists()


def test_mismatched_filtering_summary_is_rejected(tmp_path):
    (tmp_path / "cell_qc_summary.csv").write_text(
        "sample_id,cells_retained\nA,11\n", encoding="utf-8"
    )
    sample_qc = pd.DataFrame({"sample_id": ["A"], "n_cells": [12]})
    with pytest.raises(ValueError, match="does not match the analysis sample cell counts"):
        _quality(tmp_path, sample_qc)


def test_scientific_report_renders_offline(cohort_factory, tmp_path: Path):
    quarto = shutil.which(os.environ.get("QUARTO_BIN", "quarto"))
    if quarto is None:
        pytest.skip("Quarto is unavailable")
    sheet, _ = cohort_factory(tmp_path / "input")
    results = tmp_path / "run"
    run_analysis(sheet, sheet.parent, "counts", 20, 3, results)
    report = render_scientific_report(
        results, tmp_path / "report", quarto=quarto, study_context="<script> | abc"
    )
    html = report.read_text(encoding="utf-8")
    assert "No cell type has a fitted comparison" in html
    assert "No cloud billing data is attached" in html
    assert "&lt;script&gt;" in html
    assert 'href="sources/sample_qc.csv"' in html
    assert 'class="table-responsive"' in html
    assert (report.parent / "sources" / "donor_cell_proportions.csv").is_file()
