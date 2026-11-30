"""Apply reviewed cell types to a sample cohort by sample ID and barcode."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import pandas as pd

from scripts.pseudobulk import REQUIRED_COLUMNS, load_samplesheet


def apply_reviewed_labels(samplesheet: Path, labels: Path, outdir: Path) -> Path:
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    samples = load_samplesheet(samplesheet, samplesheet.parent)
    sample_ids = {sample.sample_id for sample in samples}
    payload = labels.read_bytes()
    by_sample: dict[str, dict[str, str]] = {sample_id: {} for sample_id in sample_ids}
    with io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if len(set(columns)) != len(columns) or not {
            "sample_id", "barcode", "reviewed_cell_type"
        }.issubset(columns):
            raise ValueError(
                "Reviewed labels require unique sample_id, barcode and reviewed_cell_type columns."
            )
        for line, row in enumerate(reader, start=2):
            sample_id = row["sample_id"]
            barcode = row["barcode"]
            label = (row["reviewed_cell_type"] or "").strip()
            if sample_id not in sample_ids:
                raise ValueError(f"Review row {line} has an unknown sample_id: {sample_id!r}.")
            if not barcode or not barcode.strip() or not label:
                raise ValueError(f"Review row {line} needs a barcode and a reviewed cell type.")
            sample_labels = by_sample[sample_id]
            if barcode in sample_labels:
                raise ValueError(f"Duplicate reviewed barcode {barcode!r} for sample {sample_id!r}.")
            sample_labels[barcode] = label

    outdir.parent.mkdir(parents=True, exist_ok=True)
    sample_summaries = []
    with TemporaryDirectory(prefix=f".{outdir.name}-", dir=outdir.parent) as staging_dir:
        cohort = Path(staging_dir) / "cohort"
        cohort.mkdir()
        with (
            (cohort / "samplesheet.csv").open("w", encoding="utf-8", newline="") as sheet,
            (cohort / "reviewed_label_audit.csv").open("w", encoding="utf-8", newline="") as audit,
        ):
            sheet_writer = csv.writer(sheet)
            sheet_writer.writerow(REQUIRED_COLUMNS)
            audit_writer = csv.writer(audit)
            audit_writer.writerow(
                ("sample_id", "barcode", "previous_cell_type", "reviewed_cell_type")
            )
            for index, sample in enumerate(samples, start=1):
                data = ad.read_h5ad(samplesheet.parent / sample.input_name)
                if not data.obs_names.is_unique or (data.obs_names.str.strip() == "").any():
                    raise ValueError(f"Sample {sample.sample_id!r} needs unique, nonempty barcodes.")
                if "counts" not in data.layers:
                    raise ValueError(f"Sample {sample.sample_id!r} needs layers['counts'].")
                sample_labels = by_sample[sample.sample_id]
                barcodes = set(data.obs_names)
                missing = barcodes.difference(sample_labels)
                extra = sample_labels.keys() - barcodes
                if missing or extra:
                    raise ValueError(
                        f"Review coverage mismatch for sample {sample.sample_id!r}: "
                        f"{len(missing)} missing and {len(extra)} unknown barcodes."
                    )
                reviewed = [sample_labels[barcode] for barcode in data.obs_names]
                previous = data.obs.get("cell_type", pd.Series(index=data.obs_names, dtype=str))
                previous = previous.astype("string").fillna("")
                audit_writer.writerows(
                    (sample.sample_id, barcode, before, after)
                    for barcode, before, after in zip(data.obs_names, previous, reviewed, strict=True)
                )
                data.obs["cell_type"] = pd.Categorical(reviewed)
                filename = f"sample_{index:03d}.h5ad"
                data.write_h5ad(cohort / filename)
                sheet_writer.writerow(
                    (sample.sample_id, sample.donor_id, sample.condition, sample.batch, filename)
                )
                sample_summaries.append({"sample_id": sample.sample_id, "cells": data.n_obs})
        summary = {
            "reviewed_labels_sha256": hashlib.sha256(payload).hexdigest(),
            "samples": sample_summaries,
            "cells": sum(row["cells"] for row in sample_summaries),
        }
        (cohort / "reviewed_label_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        cohort.rename(outdir)
    return outdir / "samplesheet.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samplesheet", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    try:
        print(apply_reviewed_labels(**vars(parser.parse_args())))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
