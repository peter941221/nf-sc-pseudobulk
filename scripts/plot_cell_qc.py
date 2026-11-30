"""Plot recorded per-cell quality metrics and sample thresholds without refiltering."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

METRICS = (
    ("total_counts", "min_log1p_counts", "Total counts", "ln(1 + count)", True, "Minimum"),
    ("detected_genes", "min_log1p_genes", "Detected genes", "ln(1 + genes)", True, "Minimum"),
    ("pct_mito", "max_pct_mito", "Mitochondrial counts", "Percent of total", False, "Maximum"),
    ("doublet_score", "doublet_threshold", "Doublet score", "Scrublet score", False, "Maximum"),
)
RETAINED_COLOR = "#426d78"
EXCLUDED_COLOR = "#ac6240"
THRESHOLD_COLOR = "#302c29"


def _plot_metric(axis, values, retained, cutoff: float, direction: str) -> None:
    measured = np.isfinite(values)
    if not measured.any():
        axis.text(0.5, 0.5, "No measurements", ha="center", va="center", transform=axis.transAxes)
        axis.set_xticks([])
        axis.set_yticks([])
        return
    bins = np.histogram_bin_edges(values[measured], bins=30)
    axis.hist(
        [values[measured & retained], values[measured & ~retained]],
        bins=bins,
        stacked=True,
        color=[RETAINED_COLOR, EXCLUDED_COLOR],
    )
    if np.isfinite(cutoff):
        axis.axvline(cutoff, color=THRESHOLD_COLOR, linewidth=1.2, linestyle="--")
        note = f"{direction} threshold {cutoff:.4g}"
    else:
        note = "No threshold recorded"
    axis.text(
        0.98, 0.96, note, ha="right", va="top", transform=axis.transAxes,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85},
    )
    axis.set_ylabel("Cells")


def plot_cell_qc(results_dir: Path) -> Path:
    samples = pd.read_csv(
        results_dir / "cell_qc_summary.csv",
        dtype={"sample_id": str},
        keep_default_na=False,
        na_values={threshold: [""] for _, threshold, *_ in METRICS},
    )
    cells = pd.read_csv(
        results_dir / "cell_qc.csv",
        dtype={"sample_id": str, "barcode": str},
        true_values=["True"],
        false_values=["False"],
        keep_default_na=False,
        na_values={column: [""] for column, *_ in METRICS},
    )
    if samples.empty or samples["sample_id"].eq("").any() or not samples["sample_id"].is_unique:
        raise ValueError("The QC summary needs one row per sample with unique sample IDs.")
    if cells[["sample_id", "barcode"]].eq("").any().any() or cells.duplicated(
        ["sample_id", "barcode"]
    ).any():
        raise ValueError("Cell audit needs unique sample and barcode pairs.")
    if not cells["retained"].isin([True, False]).all():
        raise ValueError("Cell audit retained values must be True or False.")
    if not set(cells["sample_id"]).issubset(samples["sample_id"]):
        raise ValueError("Cell audit contains samples missing from the QC summary.")
    groups = cells.groupby("sample_id", sort=False)
    output = results_dir / "cell_qc_thresholds.pdf"
    with TemporaryDirectory(prefix=".qc-plots-", dir=results_dir) as staging:
        staged = Path(staging) / output.name
        with PdfPages(staged, metadata={"Title": "Cell quality-control distributions"}) as pdf:
            for row in samples.itertuples(index=False):
                group = (
                    groups.get_group(row.sample_id)
                    if row.sample_id in groups.groups
                    else cells.iloc[:0]
                )
                retained = group["retained"].to_numpy(dtype=bool)
                if len(group) != row.cells_before or retained.sum() != row.cells_retained:
                    raise ValueError(f"Cell audit and QC summary counts differ for {row.sample_id!r}.")

                figure = Figure(figsize=(9, 7), layout="constrained")
                figure.suptitle(
                    f"{row.sample_id}\n{row.cells_retained:,} of {row.cells_before:,} cells retained",
                    fontsize=15,
                )
                for axis, metric in zip(figure.subplots(2, 2).flat, METRICS, strict=True):
                    column, threshold, title, units, log_scale, direction = metric
                    values = group[column].to_numpy(dtype=float) if column in group else np.array([])
                    if log_scale:
                        values = np.log1p(values)
                    if values.size == 0:
                        values = np.full(len(group), np.nan)
                    _plot_metric(axis, values, retained, getattr(row, threshold, np.nan), direction)
                    axis.set_title(title, loc="left", fontsize=11)
                    axis.set_xlabel(units)
                figure.legend(
                    handles=[
                        Patch(color=RETAINED_COLOR, label="Retained"),
                        Patch(color=EXCLUDED_COLOR, label="Excluded by any QC rule"),
                        Line2D([], [], color=THRESHOLD_COLOR, ls="--", label="Recorded threshold"),
                    ],
                    loc="outside lower center",
                    ncols=3,
                    frameon=False,
                )
                pdf.savefig(figure)
        staged.replace(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(plot_cell_qc(args.results_dir))
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
