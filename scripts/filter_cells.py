"""Filter annotated H5AD cohorts and record cell-level quality-control decisions."""

from __future__ import annotations

import argparse
import csv
import math
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from scripts.gpu_qc import CudaRowMetrics
from scripts.pseudobulk import (
    REQUIRED_COLUMNS,
    _mitochondrial_mask,
    _row_metrics,
    _validate_counts,
    load_samplesheet,
)

DOUBLET_PCA_COMPONENTS = 30


def _mad_cutoff(values: np.ndarray, multiplier: float, *, upper: bool) -> float:
    if not values.size:
        return np.nan
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad == 0:
        return np.nan
    return median + (multiplier if upper else -multiplier) * mad


def _score_doublets(
    counts: csr_matrix, rate: float, sample_id: str
) -> tuple[np.ndarray, float | None]:
    from scrublet import Scrublet

    detector = Scrublet(counts, expected_doublet_rate=rate, random_state=0)
    try:
        scores, _ = detector.scrub_doublets(
            use_approx_neighbors=False, n_prin_comps=DOUBLET_PCA_COMPONENTS, verbose=False
        )
    except (ValueError, IndexError, RuntimeError) as error:
        raise ValueError(f"Scrublet could not score sample {sample_id!r}: {error}") from error
    if scores.shape != (counts.shape[0],) or not np.isfinite(scores).all():
        raise ValueError(f"Scrublet returned invalid scores for sample {sample_id!r}.")
    return scores, getattr(detector, "threshold_", None)


def filter_cells(
    samplesheet: Path,
    outdir: Path,
    *,
    raw_layer: str = "counts",
    mad_multiplier: float = 5,
    min_retention: float = 0.7,
    qc_backend: str = "cpu",
    expected_doublet_rate: float | None = None,
    doublet_threshold: float | None = None,
) -> Path:
    if expected_doublet_rate is not None and not 0 < expected_doublet_rate < 1:
        raise ValueError("expected_doublet_rate must be between 0 and 1, exclusive.")
    if doublet_threshold is not None and (
        expected_doublet_rate is None or not 0 <= doublet_threshold <= 1
    ):
        raise ValueError(
            "doublet_threshold requires an expected doublet rate and must be in [0, 1]."
        )
    scrublet_version = None
    if expected_doublet_rate is not None:
        try:
            scrublet_version = version("scrublet")
        except PackageNotFoundError as error:
            raise ValueError("Doublet detection requires the project's doublets extra.") from error
    if not math.isfinite(mad_multiplier) or mad_multiplier <= 0:
        raise ValueError("mad_multiplier must be finite and positive.")
    if not 0 <= min_retention <= 1:
        raise ValueError("min_retention must be between 0 and 1.")
    if qc_backend not in {"cpu", "cuda"}:
        raise ValueError("qc_backend must be cpu or cuda.")
    samples = load_samplesheet(samplesheet, samplesheet.parent)
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    cuda = CudaRowMetrics() if qc_backend == "cuda" else None
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{outdir.name}-", dir=outdir.parent) as staging:
        cohort = Path(staging) / "cohort"
        cohort.mkdir()
        summaries = []
        with (
            (cohort / "samplesheet.csv").open("w", encoding="utf-8", newline="") as sheet,
            (cohort / "cell_qc.csv").open("w", encoding="utf-8", newline="") as audit,
        ):
            writer = csv.writer(sheet)
            writer.writerow(REQUIRED_COLUMNS)
            audit_writer = csv.writer(audit)
            audit_writer.writerow(
                (
                    "sample_id",
                    "barcode",
                    "total_counts",
                    "detected_genes",
                    "pct_mito",
                    "retained",
                    "reason",
                    "doublet_score",
                    "predicted_doublet",
                )
            )
            for index, sample in enumerate(samples, start=1):
                data = ad.read_h5ad(samplesheet.parent / sample.input_name)
                if not data.obs_names.is_unique or (data.obs_names.str.strip() == "").any():
                    raise ValueError(
                        f"Sample {sample.sample_id!r} needs unique, nonempty barcodes."
                    )
                if raw_layer not in data.layers:
                    raise ValueError(f"Sample {sample.sample_id!r} has no {raw_layer!r} layer.")
                counts = _validate_counts(data.layers[raw_layer], sample.sample_id, raw_layer)
                mask, feature_source = _mitochondrial_mask(data, data.var_names)
                totals, genes, mito = _row_metrics(counts, mask, cuda)
                nonempty = totals > 0
                log_totals, log_genes = np.log1p(totals), np.log1p(genes)
                minimum_total = _mad_cutoff(log_totals[nonempty], mad_multiplier, upper=False)
                minimum_genes = _mad_cutoff(log_genes[nonempty], mad_multiplier, upper=False)
                measured_mito = mito[nonempty & np.isfinite(mito)]
                maximum_mito = _mad_cutoff(measured_mito, mad_multiplier, upper=True)
                flags = {
                    "ZERO_COUNTS": ~nonempty,
                    "LOW_COUNTS": nonempty & (log_totals < minimum_total),
                    "LOW_DETECTED_GENES": nonempty & (log_genes < minimum_genes),
                    "HIGH_MITOCHONDRIAL_PERCENT": nonempty & (mito > maximum_mito),
                }
                retained = ~np.logical_or.reduce(list(flags.values()))
                scores = np.full(data.n_obs, np.nan)
                called = np.zeros(data.n_obs, dtype=bool)
                n_scored = 0
                threshold = None
                doublet_status = "NOT_REQUESTED"
                if expected_doublet_rate is not None:
                    doublet_status = "TOO_FEW_CELLS"
                    if retained.sum() > DOUBLET_PCA_COMPONENTS:
                        scores[retained], auto_threshold = _score_doublets(
                            counts[retained], expected_doublet_rate, sample.sample_id
                        )
                        n_scored = int(retained.sum())
                        threshold = (
                            doublet_threshold if doublet_threshold is not None else auto_threshold
                        )
                        doublet_status = (
                            "THRESHOLD_UNAVAILABLE" if threshold is None else "COMPLETE"
                        )
                        if threshold is not None:
                            called = scores > threshold
                            flags["PREDICTED_DOUBLET"] = called
                            retained &= ~called
                for row, barcode in enumerate(data.obs_names):
                    reasons = ";".join(reason for reason, flag in flags.items() if flag[row])
                    audit_writer.writerow(
                        (
                            sample.sample_id,
                            barcode,
                            totals[row],
                            genes[row],
                            mito[row] if np.isfinite(mito[row]) else "",
                            bool(retained[row]),
                            reasons,
                            scores[row] if np.isfinite(scores[row]) else "",
                            bool(called[row])
                            if threshold is not None and np.isfinite(scores[row])
                            else "",
                        )
                    )
                n_retained = int(retained.sum())
                fraction = n_retained / data.n_obs if data.n_obs else 0.0
                summaries.append(
                    {
                        "sample_id": sample.sample_id,
                        "cells_before": data.n_obs,
                        "cells_retained": n_retained,
                        "retention_fraction": fraction,
                        "status": "EMPTY"
                        if not n_retained
                        else "LOW_RETENTION"
                        if fraction < min_retention
                        else "PASS",
                        "median_pct_mito": float(np.median(measured_mito))
                        if measured_mito.size
                        else np.nan,
                        "mitochondrial_feature_source": feature_source,
                        "min_log1p_counts": minimum_total,
                        "min_log1p_genes": minimum_genes,
                        "max_pct_mito": maximum_mito,
                        "mad_multiplier": mad_multiplier,
                        "min_retention": min_retention,
                        "qc_backend": qc_backend,
                        "qc_device": cuda.device_name if cuda else "",
                        "doublet_status": doublet_status,
                        "doublet_cells_scored": n_scored,
                        "predicted_doublets": int(called.sum()) if threshold is not None else None,
                        "predicted_doublet_fraction": float(called.sum()) / n_scored
                        if threshold is not None
                        else None,
                        "doublet_threshold": threshold,
                        "expected_doublet_rate": expected_doublet_rate,
                        "scrublet_version": scrublet_version,
                    }
                )
                filename = f"sample_{index:03d}.h5ad"
                data[retained].write_h5ad(cohort / filename)
                writer.writerow(
                    (sample.sample_id, sample.donor_id, sample.condition, sample.batch, filename)
                )
        pd.DataFrame(summaries).to_csv(cohort / "cell_qc_summary.csv", index=False)
        cohort.rename(outdir)
    return outdir / "samplesheet.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samplesheet", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--raw-layer", default="counts")
    parser.add_argument("--mad-multiplier", type=float, default=5)
    parser.add_argument("--min-retention", type=float, default=0.7)
    parser.add_argument("--qc-backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--expected-doublet-rate", type=float)
    parser.add_argument("--doublet-threshold", type=float)
    args = parser.parse_args()
    try:
        output = filter_cells(**vars(args))
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(output)


if __name__ == "__main__":
    main()
