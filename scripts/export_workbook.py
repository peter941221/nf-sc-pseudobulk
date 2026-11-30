"""Export a verified scientific report bundle as an Excel workbook."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
from collections import defaultdict
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from scripts.interpret_expression import read_pinned_reference

DE_NUMERIC = (
    "log2FoldChange", "padj", "pvalue", "baseMean", "lfcSE", "stat",
    "n_samples", "n_donors_reference", "n_donors_test",
)
DE_COLUMNS = ("gene_id", *DE_NUMERIC, "design")
ANNOTATION_COLUMNS = ("hgnc_id", "name", "gene_group", "locus_type")
PROBABILITY_COLUMNS = {"padj", "pvalue", "nominal_p_value", "fdr_q_value",
                       "p_value", "adjusted_p_value"}
INTEGER_COLUMNS = {"n_samples", "n_donors_reference", "n_donors_test",
                   "matched_genes", "matched_targets"}
INTERPRETATION = (
    ("Pathways", "pathway_enrichment.csv", "pathway_summary.json",
     ("matched_genes", "enrichment_score", "normalized_enrichment_score", "nominal_p_value",
      "fdr_q_value")),
    ("TF activity", "tf_activity.csv", "tf_activity_summary.json",
     ("matched_targets", "activity_score", "p_value", "adjusted_p_value")),
)
BODY_FONT = Font(name="Arial", size=11, color="202936")
HEADER_FONT = Font(name="Arial", size=11, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="314254")
WRAPPED_TEXT = Alignment(vertical="top", wrap_text=True)
WRAPPED_COLUMNS = {"design", "name", "gene_group", "locus_type", "pathway", "value"}


def _verified_source(report_dir: Path, hashes: dict, name: str) -> Path:
    path = report_dir / "sources" / name
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != hashes.get(name):
            raise ValueError(f"{name} does not match the scientific report manifest.")
    return path


def _read_hgnc(content: bytes) -> dict:
    with io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not {*ANNOTATION_COLUMNS, "status", "symbol"}.issubset(reader.fieldnames or ()):
            raise ValueError("Expected an HGNC complete-set TSV with symbol and annotation fields.")
        annotations = {}
        for row in reader:
            symbol = row["symbol"]
            if row["status"] == "Approved" and symbol:
                if symbol in annotations:
                    raise ValueError(f"Duplicate approved HGNC symbol: {symbol!r}.")
                annotations[symbol] = tuple(row[name] or None for name in ANNOTATION_COLUMNS)
    return annotations


def _unique_sheet_name(label: str, used: set[str]) -> str:
    stem = re.sub(r"[\\/*?:\[\]\x00-\x1f]", "_", label).strip(" '") or "Cell type"
    name = stem[:31].rstrip("'")
    index = 1
    while name.casefold() in used:
        suffix = f" {index:03d}"
        name = stem[:31 - len(suffix)] + suffix
        index += 1
    used.add(name.casefold())
    return name


def _number(value: str, column: str) -> int | float | None:
    if not value or value.lower() in {"na", "nan"}:
        return None
    result = int(value) if column in INTEGER_COLUMNS else float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite number in {column!r}.")
    return result


def _write_table(book, name, columns, rows, numeric=()) -> None:
    sheet = book.create_sheet(name)
    sheet.sheet_view.showGridLines = False
    sheet.freeze_panes = "B2"
    sheet.row_dimensions[1].height = 28
    for index, label in enumerate(columns, start=1):
        width = max(16, min(34, len(label) + 4))
        if label in {"name", "gene_group", "pathway", "leading_edge_genes", "value"}:
            width = 53
        if name == "Read me":
            width = 39 if label == "field" else 88
        sheet.column_dimensions[get_column_letter(index)].width = width
    header = []
    for label in columns:
        cell = WriteOnlyCell(sheet, value=label)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(vertical="center", wrap_text=True)
        header.append(cell)
    sheet.append(header)
    count = 1
    for row in rows:
        if count >= 1_048_576:
            raise ValueError(f"Worksheet {name!r} exceeds the Excel row limit.")
        cells = []
        for label, value in zip(columns, row, strict=True):
            cell = WriteOnlyCell(sheet, value=value)
            cell.font = BODY_FONT
            if isinstance(value, str):
                cell.data_type = "s"
                if label in WRAPPED_COLUMNS:
                    cell.alignment = WRAPPED_TEXT
            if label in numeric:
                cell.number_format = (
                    "0.00E+00" if label in PROBABILITY_COLUMNS
                    else "#,##0" if label in INTEGER_COLUMNS else "0.000"
                )
            cells.append(cell)
        sheet.append(cells)
        count += 1
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{count}"


def export_workbook(
    report_dir: Path, hgnc: Path, hgnc_sha256: str, output: Path
) -> Path:
    if output.suffix.lower() != ".xlsx" or output.exists():
        raise ValueError("Choose a new output path ending in .xlsx.")
    manifest = json.loads((report_dir / "report_manifest.json").read_text(encoding="utf-8"))
    hashes = manifest["source_sha256"]
    de = _verified_source(report_dir, hashes, "differential_expression.csv")
    annotations = _read_hgnc(read_pinned_reference(hgnc, hgnc_sha256))

    grouped = defaultdict(list)
    gene_ids = set()
    contrasts = set()
    with de.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {*DE_COLUMNS, "status", "cell_type", "reference_condition", "test_condition"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Expected differential expression records from a fitted analysis.")
        for row in reader:
            if row["status"] != "READY":
                continue
            contrasts.add((row["reference_condition"], row["test_condition"]))
            gene_id = row["gene_id"]
            gene_ids.add(gene_id)
            group = grouped[row["cell_type"]]
            group.append((
                gene_id,
                *(_number(row[key], key) for key in DE_NUMERIC),
                row["design"],
                *annotations.get(gene_id, (None,) * len(ANNOTATION_COLUMNS)),
            ))
    if not grouped or len(contrasts) != 1:
        raise ValueError("Provide one fitted expression contrast.")
    reference, test = contrasts.pop()

    notes = [
        ("Reference condition", reference), ("Test condition", test),
        ("Gene-level p-value adjustment", "Within each cell type"),
        ("Gene annotation source", "https://www.genenames.org/download/"),
        ("HGNC TSV SHA-256", hgnc_sha256.lower()),
        ("Annotation matching", "Exact approved human symbol. Blank fields indicate unavailable data."),
        ("Distinct gene IDs", len(gene_ids)),
        ("Distinct IDs matched to HGNC", len(gene_ids.intersection(annotations))),
        ("differential_expression.csv SHA-256", hashes["differential_expression.csv"]),
    ]
    interpretation = []
    for title, filename, meta_name, numeric in INTERPRETATION:
        if filename not in hashes and meta_name not in hashes:
            continue
        path = _verified_source(report_dir, hashes, filename)
        summary = json.loads(_verified_source(report_dir, hashes, meta_name).read_text("utf-8"))
        if summary["differential_expression_sha256"] != hashes["differential_expression.csv"]:
            raise ValueError(f"{meta_name} names a different expression input.")
        with path.open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = tuple(reader.fieldnames or ())
            if not set(numeric).issubset(columns):
                raise ValueError(f"Missing numeric result columns in {filename}.")
            rows = [
                tuple(_number(row[key], key) if key in numeric else row[key] for key in columns)
                for row in reader
            ]
        interpretation.append((title, columns, rows, numeric))
        notes.extend([
            (f"{title} reference", summary.get("library_version") or summary["network_version"]),
            (f"{title} adjustment", summary["multiple_testing"]),
            (f"{filename} SHA-256", hashes[filename]),
            (f"{meta_name} SHA-256", hashes[meta_name]),
        ])
    used = {label.casefold() for label in ("Read me", *(entry[0] for entry in INTERPRETATION))}
    sheets = {_unique_sheet_name(label, used): label for label in sorted(grouped)}
    notes.extend((f"Worksheet: {name}", f"{label}, {len(grouped[label]):,} gene rows")
                 for name, label in sheets.items())

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".excel-", dir=output.parent) as staging:
        book = Workbook(write_only=True)
        _write_table(book, "Read me", ("field", "value"), notes)
        for name, label in sheets.items():
            _write_table(book, name, (*DE_COLUMNS, *ANNOTATION_COLUMNS), grouped[label], DE_NUMERIC)
        for title, columns, rows, numeric in interpretation:
            _write_table(book, title, columns, rows, numeric)
        staged = Path(staging) / output.name
        book.save(staged)
        staged.rename(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--hgnc", type=Path, required=True)
    parser.add_argument("--hgnc-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    try:
        print(export_workbook(**vars(parser.parse_args())))
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
