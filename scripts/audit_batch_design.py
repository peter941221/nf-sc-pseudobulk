"""Screen a cohort's sample-level batch and condition design before integration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from formulaic import model_matrix

from scripts.pseudobulk import load_samplesheet

UNREPORTED_BATCHES = {"not_reported", "unknown", "na", "n/a"}


def audit_batch_design(samplesheet: Path, outdir: Path) -> dict[str, object]:
    samples = load_samplesheet(samplesheet, samplesheet.parent)
    metadata = pd.DataFrame(
        [(s.batch, s.condition, s.donor_id) for s in samples],
        columns=["batch", "condition", "donor_id"],
    )
    return audit_sample_metadata(metadata, outdir)


def audit_sample_metadata(metadata: pd.DataFrame, outdir: Path) -> dict[str, object]:
    """Audit one row per sample represented in the analysis."""
    if metadata.empty:
        raise ValueError("Batch design needs at least one sample with cells.")
    batches = sorted(metadata["batch"].unique())
    conditions = sorted(metadata["condition"].unique())
    combinations = pd.MultiIndex.from_product([batches, conditions], names=["batch", "condition"])
    contingency = (
        metadata.groupby(["batch", "condition"])["donor_id"]
        .agg(n_samples="size", n_donors="nunique")
        .reindex(combinations, fill_value=0)
    )

    rank = columns = None
    if any(batch.casefold() in UNREPORTED_BATCHES for batch in batches):
        status = "BATCH_UNREPORTED"
        reason = "At least one sample has an unreported batch. Review the source batch assignments."
    elif len(conditions) < 2:
        status = "SINGLE_CONDITION"
        reason = "At least two conditions are needed to assess batch and condition confounding."
    elif len(batches) < 2:
        status = "SINGLE_BATCH"
        reason = "All samples share one batch. There is no between-batch correction to assess."
    else:
        design = model_matrix("~ C(batch) + C(condition)", metadata, output="pandas")
        rank = int(np.linalg.matrix_rank(design.to_numpy(dtype=float)))
        columns = design.shape[1]
        if rank < columns:
            status = "CONFOUNDED"
            reason = "One or more condition effects cannot be separated from batch."
        else:
            status = "FULL_RANK"
            reason = "The sample-level model separates batch and condition. Check each donor-level cell type separately."

    report = {
        "status": status,
        "reason": reason,
        "n_samples": len(metadata),
        "n_donors": int(metadata["donor_id"].nunique()),
        "batches": batches,
        "conditions": conditions,
        "sample_design_rank": rank,
        "sample_design_columns": columns,
    }
    outdir.mkdir(parents=True, exist_ok=True)
    contingency.to_csv(outdir / "batch_design_counts.csv")
    (outdir / "batch_design.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samplesheet", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--require-identifiable", action="store_true")
    args = parser.parse_args()
    try:
        report = audit_batch_design(args.samplesheet, args.outdir)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"{report['status']}: {report['reason']}")
    if args.require_identifiable and report["status"] != "FULL_RANK":
        parser.exit(1)


if __name__ == "__main__":
    main()
