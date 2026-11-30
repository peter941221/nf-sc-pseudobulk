from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

from anndata import read_h5ad
from scipy import sparse

from scripts.audit_batch_design import audit_batch_design
from scripts.filter_cells import filter_cells
from scripts.pseudobulk import run_analysis
from scripts.report import render_report


class ReportLinks(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: set[str] = set()

    def handle_starttag(self, tag, attrs) -> None:
        if tag == "a":
            self.links.add(dict(attrs)["href"])


def test_report_shows_paired_donors_qc_skips_and_source_files(
    cohort_factory, tmp_path: Path
) -> None:
    samplesheet, _ = cohort_factory(
        tmp_path / "inputs", disease_donors=4, paired=True, variable_counts=True
    )
    sample_path = samplesheet.parent / "disease_04.h5ad"
    adata = read_h5ad(sample_path)
    labels = adata.obs["cell_type"].astype(str)
    labels.iloc[0] = "Minority <cells>"
    labels.loc[labels == "T cell"] = "Sparse type"
    adata.obs["cell_type"] = labels
    adata.write_h5ad(sample_path)

    output = tmp_path / "results"
    run_analysis(
        samplesheet,
        samplesheet.parent,
        "counts",
        20,
        3,
        output,
        reference_condition="control",
        test_condition="disease",
    )
    path = render_report(output)
    report = path.read_text(encoding="utf-8")
    assert path == output / "report.html"
    assert "disease vs control (reference)" in report
    assert "<td>B cell</td><td>3</td><td>4</td><td>Analyzed</td>" in report
    assert "<td>P01</td><td>control</td>" in report
    assert "<td>control_01</td><td>Included</td>" in report
    assert "<td>P04</td><td>disease</td>" in report
    assert "<td>disease_04</td><td>Excluded: incomplete pair</td>" in report
    assert "<td>Minority &lt;cells&gt;</td><td>0</td><td>0</td><td>Skipped</td>" in report
    assert "No sample reached the minimum cell count" in report
    assert "<td>Sparse type</td><td>0</td><td>1</td><td>Skipped</td>" in report
    assert "Fewer than 3 donors" in report
    assert "<td>ENSG1</td>" in report

    parser = ReportLinks()
    parser.feed(report)
    assert {
        "sample_qc.csv",
        "pseudobulk_samples.tsv",
        "differential_expression.csv",
    } <= parser.links
    assert all((output / href).is_file() for href in parser.links if not href.startswith("#"))


def test_report_describes_counts_only(cohort_factory, tmp_path: Path) -> None:
    samplesheet, _ = cohort_factory(tmp_path / "inputs")
    output = tmp_path / "results"
    run_analysis(samplesheet, samplesheet.parent, "counts", 20, 3, output)

    report = render_report(output).read_text(encoding="utf-8")

    assert "<dd>Counts only</dd>" in report
    assert "Comparison not requested" in report
    assert "Counts available" in report
    assert "No model fitted" in report
    assert "<h3>Gene results</h3>" not in report
    assert 'id="quality-audits"' not in report


def test_report_shows_non_estimable_design_reason(cohort_factory, tmp_path: Path) -> None:
    samplesheet, _ = cohort_factory(tmp_path / "inputs", confounded_batch=True)
    output = tmp_path / "results"
    run_analysis(
        samplesheet,
        samplesheet.parent,
        "counts",
        20,
        3,
        output,
        reference_condition="control",
        test_condition="disease",
    )

    report = render_report(output).read_text(encoding="utf-8")

    assert "No comparison could be fitted" in report
    assert "<td>B cell</td><td>3</td><td>3</td><td>Skipped</td>" in report
    assert "one or more model terms are confounded" in report
    assert "No model fitted" in report


def test_report_surfaces_generated_quality_and_batch_warnings(cohort_factory, tmp_path: Path):
    sheet, rows = cohort_factory(tmp_path / "inputs", confounded_batch=True)
    changed_sample = sheet.parent / rows[0]["input"]
    affected = read_h5ad(changed_sample)
    counts = affected.layers["counts"].tolil()
    counts[0] = 0
    affected.layers["counts"] = sparse.csr_matrix(counts)
    affected.write_h5ad(changed_sample)
    filtered = filter_cells(sheet, tmp_path / "filtered", min_retention=1)
    output = tmp_path / "results"
    run_analysis(filtered, filtered.parent, "counts", 20, 3, output)
    audit_batch_design(filtered, output)
    for name in ("cell_qc_summary.csv", "cell_qc.csv"):
        (output / name).write_bytes((filtered.parent / name).read_bytes())

    path = render_report(output)
    content = path.read_text(encoding="utf-8")
    overview = content.split('id="quality-audits"', 1)[1].split('id="cell-types"', 1)[0]
    assert "Batch and condition are confounded" in overview
    assert "Model rank 2 of 3" in overview
    assert "1 sample needs quality review" in overview
    assert '<tr class="flagged-row"><td>control_01</td><td>Retention below threshold</td>' in overview
    assert "<td>47 / 48</td>" in overview
    assert "97.9%" in overview and "100.0%" in overview
    assert "Median mitochondrial %" in overview and "Predicted doublet %" in overview
    for name in ("batch_design.json", "batch_design_counts.csv", "cell_qc_summary.csv", "cell_qc.csv"):
        assert f'href="{name}"' in overview
        assert (output / name).is_file()


def test_report_reads_qc_summary_from_before_doublet_scoring(cohort_factory, tmp_path: Path):
    sheet, _ = cohort_factory(tmp_path / "inputs")
    output = tmp_path / "results"
    run_analysis(sheet, sheet.parent, "counts", 20, 3, output)
    (output / "cell_qc_summary.csv").write_text(
        "sample_id,cells_retained,cells_before,retention_fraction,status,median_pct_mito,"
        "min_retention\n"
        "control_01,40,48,0.833333,PASS,10,0.7\n",
        encoding="utf-8",
    )
    report = render_report(output).read_text(encoding="utf-8")
    assert "<td>83.3%</td><td>70.0%</td><td>10.0%</td><td>Unavailable</td>" in report
    assert 'href="cell_qc.csv"' not in report
