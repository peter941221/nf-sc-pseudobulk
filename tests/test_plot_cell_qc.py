import numpy as np
import pytest
from matplotlib.figure import Figure

from scripts.plot_cell_qc import _plot_metric, plot_cell_qc


def test_qc_histogram_preserves_outcomes_and_exact_cutoff():
    axis = Figure().subplots()
    _plot_metric(axis, np.array([0.0, 1.0, 2.0, np.nan]),
                 np.array([False, True, True, False]), 0.75, "Minimum")
    assert tuple(axis.lines[0].get_xdata()) == (0.75, 0.75)
    assert [sum(bar.get_height() for bar in container) for container in axis.containers] == [2, 1]


def test_qc_plot_distinguishes_missing_values_from_missing_cutoff():
    figure = Figure()
    measured, unmeasured = figure.subplots(1, 2)
    _plot_metric(measured, np.array([0.0]), np.array([True]), np.nan, "Maximum")
    _plot_metric(unmeasured, np.array([np.nan]), np.array([True]), np.nan, "Maximum")
    assert measured.texts[0].get_text() == "No threshold recorded"
    assert unmeasured.texts[0].get_text() == "No measurements"
    assert not measured.lines and not unmeasured.lines


def test_qc_plots_accept_empty_samples_and_legacy_input(tmp_path):
    (tmp_path / "cell_qc_summary.csv").write_text(
        "sample_id,cells_before,cells_retained,min_log1p_counts,min_log1p_genes,max_pct_mito\n"
        "NA,1,1,1.5,,\nempty,0,0,,,\n",
        encoding="utf-8",
    )
    audit = tmp_path / "cell_qc.csv"
    audit.write_text(
        "sample_id,barcode,total_counts,detected_genes,pct_mito,retained\nNA,001,10,2,,True\n",
        encoding="utf-8",
    )
    output = plot_cell_qc(tmp_path)
    original = output.read_bytes()
    assert original.startswith(b"%PDF-")
    audit.write_text(audit.read_text().replace("True", "False"), encoding="utf-8")
    with pytest.raises(ValueError, match="counts differ"):
        plot_cell_qc(tmp_path)
    assert output.read_bytes() == original
