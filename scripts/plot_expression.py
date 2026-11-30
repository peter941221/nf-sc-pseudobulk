"""Export vector figures from a scientific report bundle."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import wrap

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from scripts.interpret_expression import read_pinned_reference

EXPRESSION = "differential_expression.csv"
PATHWAYS = "pathway_enrichment.csv"
PLOT_FLOOR = 1e-300
NEGATIVE = "#316788"
POSITIVE = "#a04e39"
NEUTRAL = "#b9bdc1"


def _source(report_dir: Path, hashes: dict, filename: str) -> bytes:
    return read_pinned_reference(report_dir / "sources" / filename, hashes[filename])


def _read_table(content: bytes, labels: tuple, numbers: tuple) -> pd.DataFrame:
    table = pd.read_csv(
        BytesIO(content), dtype={key: str for key in labels}, keep_default_na=False,
        na_values={key: ["", "NA", "NaN", "nan"] for key in numbers},
    )
    if missing := {*labels, *numbers}.difference(table.columns):
        raise ValueError(f"Missing figure source columns: {', '.join(sorted(missing))}.")
    for key in numbers:
        table[key] = pd.to_numeric(table[key], errors="raise")
    return table


def _validate_probabilities(values: pd.Series) -> None:
    if not values.dropna().between(0, 1).all():
        raise ValueError("Figure probabilities must be between 0 and 1.")


def _volcano(group: pd.DataFrame, title: str, contrast: str, alpha: float, effect: float):
    valid = group.loc[group["padj"].notna() & np.isfinite(group["log2FoldChange"])]
    if valid.empty:
        return None
    x = valid["log2FoldChange"].to_numpy()
    p = valid["padj"].to_numpy()
    y = -np.log10(np.maximum(p, PLOT_FLOOR))
    highlighted = (p <= alpha) & (np.abs(x) >= effect)
    figure = Figure(figsize=(7.1, 4.6), layout="constrained")
    axis = figure.subplots()
    for points, color, label in (
        (~highlighted, NEUTRAL, "Below either cutoff"),
        (highlighted & (x < 0), NEGATIVE, "Lower in test"),
        (highlighted & (x >= 0), POSITIVE, "Higher in test"),
    ):
        axis.scatter(x[points], y[points], color=color, s=8, linewidths=0,
                     alpha=0.7, label=f"{label} ({points.sum():,})")
    axis.axhline(-np.log10(alpha), color="#52545a", linestyle="--", linewidth=0.7)
    for cutoff in (-effect, effect):
        axis.axvline(cutoff, color="#52545a", linestyle="--", linewidth=0.7)
    caption = f"{len(valid):,} genes plotted of {len(group):,} fitted"
    if (p < PLOT_FLOOR).any():
        caption += f" | {(p < PLOT_FLOOR).sum():,} values shown at 300"
    axis.set(title=f"{title}\n{caption}", xlabel=f"Log2 fold change ({contrast})",
             ylabel="−log10(adjusted p-value within cell type)")
    axis.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.18), ncols=3, frameon=False,
        title=f"Highlight cutoffs: adjusted p ≤ {alpha:g} and |log2 fold change| ≥ {effect:g}",
    )
    return figure


def _lollipop(group: pd.DataFrame, title: str, contrast: str, alpha: float, top: int):
    eligible = group.loc[
        group["fdr_q_value"].notna() & np.isfinite(group["normalized_enrichment_score"])
    ]
    if eligible.empty:
        return None
    selected = eligible.assign(magnitude=eligible["normalized_enrichment_score"].abs())
    selected = selected.sort_values(
        ["fdr_q_value", "magnitude", "pathway"], ascending=[True, False, True]
    ).head(top)
    scores = selected["normalized_enrichment_score"].to_numpy()
    y = np.arange(len(selected))
    labels = ["\n".join(wrap(name, width=52)) for name in selected["pathway"]]
    height = 2 + 0.27 * sum(label.count("\n") + 2 for label in labels)
    figure = Figure(figsize=(9.2, height), layout="constrained")
    axis = figure.subplots()
    colors = np.where(scores < 0, NEGATIVE, POSITIVE)
    axis.hlines(y, 0, scores, color=colors, linewidth=1.15)
    significant = selected["fdr_q_value"].to_numpy() <= alpha
    axis.scatter(scores[significant], y[significant], color=colors[significant], s=32)
    axis.scatter(scores[~significant], y[~significant], facecolors="white",
                 edgecolors=colors[~significant], s=32)
    axis.axvline(0, color="#52545a", linewidth=0.7)
    axis.set(
        title=f"{title}\n{len(selected)} of {len(eligible):,} pathways ranked by FDR q-value",
        xlabel=f"Normalized enrichment score ({contrast})\nFilled circles: FDR q ≤ {alpha:g}",
        yticks=y, yticklabels=labels,
    )
    axis.invert_yaxis()
    return figure


def plot_expression(
    report_dir: Path, outdir: Path, alpha: float = 0.05, effect: float = 1, top: int = 10,
) -> Path:
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    if not 0 < alpha < 1 or not np.isfinite(effect) or effect <= 0 or top < 1:
        raise ValueError("Use 0 < alpha < 1, a finite positive effect cutoff, and top >= 1.")
    hashes = json.loads((report_dir / "report_manifest.json").read_text("utf-8"))["source_sha256"]
    contrast_columns = ["reference_condition", "test_condition"]
    genes = _read_table(
        _source(report_dir, hashes, EXPRESSION),
        ("cell_type", "gene_id", "status", *contrast_columns), ("log2FoldChange", "padj"),
    )
    genes = genes.loc[genes["status"].eq("READY")]
    contrasts = genes[contrast_columns].drop_duplicates()
    if len(contrasts) != 1 or contrasts.iloc[0].str.strip().eq("").any():
        raise ValueError("Provide a single fitted contrast with named conditions.")
    if genes[["cell_type", "gene_id"]].apply(lambda col: col.str.strip().eq("")).any().any():
        raise ValueError("Fitted rows need nonempty cell types and gene IDs.")
    if genes.duplicated(["cell_type", "gene_id"]).any():
        raise ValueError("Fitted rows must have unique gene IDs within each cell type.")
    _validate_probabilities(genes["padj"])
    reference, test = contrasts.iloc[0]
    contrast = f"{test} vs {reference}"
    pathway_groups = {}
    source_hashes = {EXPRESSION: hashes[EXPRESSION]}
    if PATHWAYS in hashes or "pathway_summary.json" in hashes:
        summary_name = "pathway_summary.json"
        summary = json.loads(_source(report_dir, hashes, summary_name))
        if summary["differential_expression_sha256"] != hashes[EXPRESSION]:
            raise ValueError("Pathway summary names a different expression input.")
        pathways = _read_table(
            _source(report_dir, hashes, PATHWAYS), ("cell_type", "pathway"),
            ("normalized_enrichment_score", "fdr_q_value"),
        )
        _validate_probabilities(pathways["fdr_q_value"])
        if pathways["pathway"].str.strip().eq("").any():
            raise ValueError("Pathway rows need nonempty pathway names.")
        if not set(pathways["cell_type"]).issubset(genes["cell_type"]):
            raise ValueError("Pathway cell types must be fitted in the expression source.")
        pathway_groups = dict(iter(pathways.groupby("cell_type", sort=False)))
        source_hashes.update({PATHWAYS: hashes[PATHWAYS], summary_name: hashes[summary_name]})

    outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".expression-plots-", dir=outdir.parent) as staging:
        output = Path(staging) / "figures"
        output.mkdir()
        records = []
        for index, (label, group) in enumerate(genes.groupby("cell_type", sort=True), 1):
            figures = {"volcano": _volcano(group, label, contrast, alpha, effect)}
            if label in pathway_groups:
                figures["pathways"] = _lollipop(pathway_groups[label], label, contrast, alpha, top)
            record = {"cell_type": label}
            for name, figure in figures.items():
                record[name] = []
                if figure is not None:
                    for ext in ("pdf", "svg"):
                        filename = f"{index:03d}_{name}.{ext}"
                        figure.savefig(output / filename, dpi=300)
                        record[name].append(filename)
            records.append(record)
        manifest = {
            "source_sha256": source_hashes, "matplotlib": version("matplotlib"),
            "contrast": contrasts.iloc[0].to_dict(), "alpha": alpha,
            "volcano_minimum_absolute_log2_fold_change": effect,
            "volcano_display_probability_floor": PLOT_FLOOR,
            "maximum_pathways_per_cell_type": top, "cell_types": records,
        }
        (output / "figures_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
        )
        output.rename(outdir)
    return outdir / "figures_manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--effect", type=float, default=1)
    parser.add_argument("--top", type=int, default=10)
    try:
        print(plot_expression(**vars(parser.parse_args())))
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
