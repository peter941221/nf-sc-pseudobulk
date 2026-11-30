"""Render an offline HTML report beside a completed workflow's result tables."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from html import escape
from pathlib import Path
from string import Template

GENE_PREVIEW_LIMIT = 10
RESULT_FILES = (
    ("sample_qc.csv", "Sample quality control"),
    ("pseudobulk_qc.csv", "Donor-level quality control"),
    ("batch_condition.csv", "Samples by batch and condition"),
    ("pseudobulk_samples.tsv", "Count matrix columns and source samples"),
    ("pseudobulk_features.tsv", "Count matrix rows and gene IDs"),
    ("pseudobulk_counts.mtx", "Count matrix"),
    ("differential_expression_designs.csv", "Model decisions and skip reasons"),
    ("differential_expression.csv", "Full gene results"),
    ("differential_expression_summary.json", "Comparison summary"),
    ("run_summary.json", "Run parameters and software versions"),
)
COMPARISON_STATUS = {
    "complete": "Complete",
    "partial": "Partially complete",
    "not_requested": "Comparison not requested",
    "no_eligible_cell_types": "No eligible cell types",
    "not_estimable": "No comparison could be fitted",
}
BATCH_STATUS = {
    "FULL_RANK": "Batch and condition are separable at sample level",
    "CONFOUNDED": "Batch and condition are confounded",
    "BATCH_UNREPORTED": "Batch information is missing",
    "SINGLE_BATCH": "Only one batch is present",
    "SINGLE_CONDITION": "Only one condition is present",
}


def _read_by_cell_type(path: Path, *, delimiter: str = ",", limit: int | None = None) -> dict:
    groups = defaultdict(list)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=delimiter):
            group = groups[row["cell_type"]]
            if limit is None or len(group) < limit:
                group.append(row)
    return groups


def _table(headers, rows, *, flagged_rows: frozenset[int] = frozenset()) -> str:
    heading = "".join(f'<th scope="col">{escape(header)}</th>' for header in headers)
    body = "".join(
        ('<tr class="flagged-row">' if index in flagged_rows else "<tr>")
        + "".join(f"<td>{escape(str(value))}</td>" for value in row)
        + "</tr>"
        for index, row in enumerate(rows)
    )
    return (
        f'<div class="table-scroll"><table><thead><tr>{heading}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def _effect(value: str) -> str:
    return format(float(value), ".3g") if value else "Unavailable"


def _qc_rows(samples: list[dict[str, str]]) -> list[tuple]:
    status_labels = {
        "PASS": "Pass",
        "EMPTY": "No cells retained",
        "LOW_RETENTION": "Retention below threshold",
    }
    rows = []
    for row in samples:
        mito = row["median_pct_mito"]
        doublets = row.get("predicted_doublet_fraction")
        rows.append(
            (
                row["sample_id"],
                status_labels.get(row["status"], row["status"]),
                f"{row['cells_retained']} / {row['cells_before']}",
                f"{float(row['retention_fraction']):.1%}",
                f"{float(row['min_retention']):.1%}",
                f"{float(mito):.1f}%" if mito else "Unavailable",
                f"{float(doublets):.1%}" if doublets else "Unavailable",
            )
        )
    return rows


def _audit_overview(results_dir: Path) -> str:
    sections = []
    batch_path = results_dir / "batch_design.json"
    if batch_path.is_file():
        batch = json.loads(batch_path.read_text(encoding="utf-8"))
        status = batch["status"]
        status_label = BATCH_STATUS.get(status, str(status))
        style = ' class="report-warning"' if status != "FULL_RANK" else ""
        links = '<a href="batch_design.json">Batch audit record</a>'
        if (results_dir / "batch_design_counts.csv").is_file():
            links += ' · <a href="batch_design_counts.csv">Batch-by-condition counts</a>'
        rank = batch.get("sample_design_rank")
        rank_text = (
            f" Model rank {escape(str(rank))} of {escape(str(batch['sample_design_columns']))}."
            if rank is not None
            else ""
        )
        sections.append(
            f"<div{style}><p><strong>{escape(status_label)}.</strong> "
            f"{escape(batch['reason'])}{rank_text}</p><p>{links}</p></div>"
        )

    summary = results_dir / "cell_qc_summary.csv"
    if summary.is_file():
        with summary.open(encoding="utf-8", newline="") as handle:
            samples = list(csv.DictReader(handle))
        flagged = frozenset(i for i, row in enumerate(samples) if row["status"] != "PASS")
        links = '<a href="cell_qc_summary.csv">Sample filtering summary</a>'
        if (results_dir / "cell_qc.csv").is_file():
            links += ' · <a href="cell_qc.csv">Cell filtering decisions</a>'
        if (results_dir / "cell_qc_thresholds.pdf").is_file():
            links += ' · <a href="cell_qc_thresholds.pdf">Quality threshold plots (PDF)</a>'
        if flagged:
            n = len(flagged)
            label = "sample needs" if n == 1 else "samples need"
            sections.append(
                f'<div class="report-warning"><p><strong>{n} {label} quality review.</strong></p>'
                "</div>"
            )
        sections.append(
            _table(
                (
                    "Sample",
                    "Status",
                    "Cells retained",
                    "Retention",
                    "Minimum retention",
                    "Median mitochondrial %",
                    "Predicted doublet %",
                ),
                _qc_rows(samples),
                flagged_rows=flagged,
            )
            + f"<p>{links}</p>"
        )

    if not sections:
        return ""
    return (
        '<section id="quality-audits" aria-labelledby="quality-audits-title">'
        '<h2 id="quality-audits-title">Quality and batch checks</h2>'
        + "\n".join(sections)
        + "</section>"
    )


def _donor_rows(matrix_rows: list[dict], design: dict | None) -> list[tuple]:
    conditions_by_donor = defaultdict(set)
    for row in matrix_rows:
        conditions_by_donor[row["donor_id"]].add(row["condition"])

    rows = []
    for row in matrix_rows:
        if not design or design["status"] != "READY":
            membership = "No model fitted"
        elif design["mode"] == "paired" and len(conditions_by_donor[row["donor_id"]]) < 2:
            membership = "Excluded: incomplete pair"
        else:
            membership = "Included"
        rows.append(
            (
                row["donor_id"],
                row["condition"],
                row["pseudobulk_id"],
                row["n_cells"],
                row["sample_ids"],
                membership,
            )
        )
    return rows


def _cell_status(
    sample_rows: list[dict], matrix_rows: list[dict], design: dict | None, min_donors: int
) -> tuple[str, str]:
    if design:
        if design["status"] == "READY":
            return "Analyzed", f"{design['mode'].capitalize()} model ({design['design']})."
        return "Skipped", design["reason"]
    if matrix_rows:
        return "Counts available", "Differential expression was not requested."
    if any(row["status"] == "PASS" for row in sample_rows):
        return (
            "Skipped",
            f"Fewer than {min_donors} donors in at least one condition after sample QC.",
        )
    return "Skipped", "No sample reached the minimum cell count for this cell type."


def _cell_details(
    cell_type: str, matrix_rows: list[dict], design: dict | None, gene_rows: list[dict]
) -> str:
    sections = [f"<details><summary>{escape(cell_type)}</summary>"]
    sections.append(
        _table(
            (
                "Donor",
                "Condition",
                "Matrix column ID",
                "Cells",
                "Source samples",
                "Model membership",
            ),
            _donor_rows(matrix_rows, design),
        )
    )
    if gene_rows:
        sections.append(
            "<h3>Gene results</h3><p>Up to 10 rows in adjusted p-value order. "
            '<a href="differential_expression.csv">Open all gene results</a>.</p>'
        )
        sections.append(
            _table(
                ("Gene ID", "Log2 fold change", "Adjusted p-value"),
                (
                    (row["gene_id"], _effect(row["log2FoldChange"]), _effect(row["padj"]))
                    for row in gene_rows
                ),
            )
        )
    sections.append("</details>")
    return "\n".join(sections)


def render_report(results_dir: Path) -> Path:
    run = json.loads((results_dir / "run_summary.json").read_text(encoding="utf-8"))
    comparison = run["differential_expression"]
    designs = {row["cell_type"]: row for row in comparison.get("designs", [])}
    samples = _read_by_cell_type(results_dir / "sample_qc.csv")
    matrix = _read_by_cell_type(results_dir / "pseudobulk_samples.tsv", delimiter="\t")
    genes = _read_by_cell_type(
        results_dir / "differential_expression.csv", limit=GENE_PREVIEW_LIMIT
    )
    conditions = sorted({row["condition"] for group in samples.values() for row in group})

    overview_rows = []
    details = []
    for cell_type, sample_rows in sorted(samples.items()):
        matrix_rows = matrix.get(cell_type, [])
        design = designs.get(cell_type)
        donors = defaultdict(set)
        for row in sample_rows:
            if row["status"] == "PASS":
                donors[row["condition"]].add(row["donor_id"])
        status, reason = _cell_status(
            sample_rows, matrix_rows, design, run["min_donors_per_condition"]
        )
        overview_rows.append(
            (cell_type, *(len(donors[group]) for group in conditions), status, reason)
        )
        if matrix_rows:
            details.append(_cell_details(cell_type, matrix_rows, design, genes.get(cell_type, [])))

    reference, test = comparison["reference_condition"], comparison["test_condition"]
    contrast = f"{test} vs {reference} (reference)" if reference and test else "Counts only"
    status_label = COMPARISON_STATUS[comparison["status"]]
    inputs = f"{run['sample_count']} samples · {run['feature_count']} genes · {run['pseudobulk_count']} matrix columns"
    overview = _table(("Cell type", *conditions, "Outcome", "Reason or model"), overview_rows)
    files = "\n".join(
        f'<li><a href="{filename}">{filename}</a><span>{label}</span></li>'
        for filename, label in RESULT_FILES
    )

    template = Template(
        Path(__file__).with_name("report_template.html").read_text(encoding="utf-8")
    )
    details_hint = ""
    if details:
        details_hint = "<p>Open a cell type to see its donor counts and model membership.</p>"
    if genes:
        details_hint += (
            "<p>Positive log2 fold changes indicate higher expression in the tested condition. "
            "Adjusted p-values account for testing multiple genes within each cell type.</p>"
        )
    html = template.substitute(
        contrast=escape(contrast),
        status=escape(status_label),
        inputs=escape(inputs),
        audit_overview=_audit_overview(results_dir),
        min_cells=escape(str(run["min_cells_per_sample"])),
        min_donors=escape(str(run["min_donors_per_condition"])),
        overview=overview,
        details_hint=details_hint,
        details="\n".join(details) or "<p>No donor counts passed both gates.</p>",
        files=files,
    )
    destination = results_dir / "report.html"
    destination.write_text(html, encoding="utf-8")
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        destination = render_report(args.results_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.error(f"Could not read workflow results in {args.results_dir}: {error}")
    print(destination)


if __name__ == "__main__":
    main()
