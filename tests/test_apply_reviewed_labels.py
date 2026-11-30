import csv
import hashlib
import json

import anndata as ad
import pytest

from scripts.apply_reviewed_labels import apply_reviewed_labels


@pytest.fixture
def review_inputs(tmp_path, cohort_factory):
    sheet, rows = cohort_factory(
        tmp_path, control_donors=1, disease_donors=1, cells_per_type=2
    )
    reviews = []
    for row in rows:
        path = tmp_path / row["input"]
        data = ad.read_h5ad(path)
        data.obs_names = ["bc1", "bc2", "bc3", "bc4"]
        data.obs["predicted_cell_type"] = "Prediction"
        if row["condition"] == "control":
            del data.obs["cell_type"]
        data.write_h5ad(path)
        label = f"Reviewed {row['condition']}"
        reviews.extend(
            (row["sample_id"], barcode, f"{label} {barcode}")
            for barcode in reversed(data.obs_names)
        )
    return sheet, rows, reviews


def write_review(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("sample_id", "barcode", "reviewed_cell_type"))
        writer.writerows(rows)


def test_review_matches_by_sample_and_barcode_and_preserves_counts(tmp_path, review_inputs):
    sheet, rows, reviews = review_inputs
    labels = tmp_path / "review.csv"
    write_review(labels, reviews)
    published = apply_reviewed_labels(sheet, labels, tmp_path / "published")
    with published.open(newline="", encoding="utf-8") as handle:
        output_rows = list(csv.DictReader(handle))
    for original_row, reviewed_row in zip(rows, output_rows, strict=True):
        source = ad.read_h5ad(sheet.parent / original_row["input"])
        data = ad.read_h5ad(published.parent / reviewed_row["input"])
        assert data.obs_names.equals(source.obs_names)
        assert data.var_names.equals(source.var_names)
        assert (data.layers["counts"] != source.layers["counts"]).nnz == 0
        assert (data.X != source.X).nnz == 0
        assert data.obs["predicted_cell_type"].eq("Prediction").all()
        assert list(data.obs["cell_type"]) == [
            f"Reviewed {original_row['condition']} {barcode}" for barcode in data.obs_names
        ]
        for field in ("sample_id", "donor_id", "condition", "batch"):
            assert reviewed_row[field] == original_row[field]
    with (published.parent / "reviewed_label_audit.csv").open(newline="", encoding="utf-8") as handle:
        audit = list(csv.DictReader(handle))
    assert audit[0]["previous_cell_type"] == ""
    assert audit[4]["previous_cell_type"] == "B cell"
    summary = json.loads((published.parent / "reviewed_label_summary.json").read_text())
    assert summary["cells"] == 8
    assert summary["reviewed_labels_sha256"] == hashlib.sha256(labels.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ("duplicate", "Duplicate reviewed barcode"),
        ("missing", "1 missing and 0 unknown barcodes"),
        ("unknown_barcode", "1 missing and 1 unknown barcodes"),
        ("unknown_sample", "unknown sample_id"),
        ("blank_label", "reviewed cell type"),
    ],
)
def test_invalid_review_does_not_publish(tmp_path, review_inputs, change, error):
    sheet, _, reviews = review_inputs
    sample_id, barcode, label = reviews[-1]
    invalid_tail = {
        "duplicate": [reviews[-2]],
        "missing": [],
        "unknown_barcode": [(sample_id, "absent", label)],
        "unknown_sample": [("absent", barcode, label)],
        "blank_label": [(sample_id, barcode, " ")],
    }
    labels = tmp_path / "review.csv"
    write_review(labels, reviews[:-1] + invalid_tail[change])
    output = tmp_path / "published"
    with pytest.raises(ValueError, match=error):
        apply_reviewed_labels(sheet, labels, output)
    assert not output.exists()
