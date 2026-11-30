"""Render an offline Quarto report and bundle the evidence it cites."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

HEADER = """---
title: "Single-cell expression report"
format:
  html:
    embed-resources: true
    toc: true
    toc-location: right
    theme: default
execute:
  enabled: false
---
"""
OPTIONAL_EVIDENCE = (
    "cell_qc_summary.csv", "cell_qc.csv", "cell_qc_thresholds.pdf",
    "batch_design.json", "batch_design_counts.csv", "batch_condition.csv",
)
TEXT_ESCAPES = str.maketrans({char: f"&#{ord(char)};" for char in r'&<>|[]{}*_`\#~$!'})


def _text(value: object) -> str:
    return " ".join(str(value).split()).translate(TEXT_ESCAPES)


def _table(header: tuple, rows) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines.extend("| " + " | ".join(_text(value) for value in row) + " |" for row in rows)
    return '::: {.table-responsive tabindex="0"}\n\n' + "\n".join(lines) + "\n\n:::"


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _copy_interpretation(source, folder, table, summary, digest):
    meta_path = source / summary
    meta = _json(meta_path)
    if meta["differential_expression_sha256"] != digest:
        raise ValueError(f"{summary} does not match the bundled differential expression input.")
    shutil.copyfile(meta_path, folder / summary)
    shutil.copyfile(source / table, folder / table)
    return pd.read_csv(folder / table, keep_default_na=False), meta


def _top_hit(table, key, effect, probability, names):
    if table.empty:
        return {}
    tested = table.assign(
        probability=pd.to_numeric(table[probability], errors="coerce"),
        magnitude=pd.to_numeric(table[effect], errors="coerce").abs(),
    ).dropna(subset=["probability", "magnitude"])
    ordered = tested.sort_values(
        ["probability", "magnitude", key], ascending=[True, False, True]
    ).drop_duplicates("cell_type")
    return {
        row["cell_type"]: f"{row[key]} ({float(row[effect]):+.3g}; {names} {row['probability']:.2g})"
        for _, row in ordered.iterrows()
    }


def _composition(sample_qc: pd.DataFrame, sources: Path) -> str:
    counts = sample_qc.groupby(["condition", "donor_id", "cell_type"])["n_cells"].sum().unstack(
        fill_value=0
    )
    totals = counts.sum(axis=1)
    fractions = counts.loc[totals.gt(0)].div(totals[totals.gt(0)], axis=0)
    if fractions.empty:
        return "No donor-condition pairs contained cells."
    fractions.to_csv(sources / "donor_cell_proportions.csv")
    means = fractions.groupby(level="condition").mean()
    donor_counts = fractions.groupby(level="condition").size()
    figure = Figure(figsize=(8, max(3, 1.5 + 0.34 * len(means.columns))), layout="constrained")
    axis = figure.subplots()
    for condition, row in means.iterrows():
        axis.scatter(row, row.index, label=str(condition), s=32)
    axis.invert_yaxis()
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    axis.set(xlim=(0, min(1, max(0.1, float(means.to_numpy().max()) * 1.12))),
             xlabel="Mean donor proportion")
    axis.legend(frameon=False)
    axis.grid(axis="x", alpha=0.2)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(sources / "cell_composition.svg")
    table = _table(
        ("Cell type", *(f"{_text(cond)} (n={donor_counts[cond]})" for cond in means.index)),
        ((name, *(f"{means.loc[cond, name]:.1%}" for cond in means.index)) for name in means),
    )
    return "![Mean cell composition by condition](sources/cell_composition.svg)\n\n" + table


def _quality(sources: Path, sample_qc: pd.DataFrame) -> tuple[str, str]:
    sections = []
    warnings = []
    if (batch := sources / "batch_design.json").is_file():
        audit = _json(batch)
        text = f"**{_text(audit['status'])}**. {_text(audit['reason'])}"
        if audit["status"] != "FULL_RANK":
            text = f"::: {{.callout-warning}}\n{text}\n:::"
            warnings.append(_text(audit["status"]))
        sections.append(text)
    else:
        sections.append("Batch audit evidence was not supplied.")
    if (summary := sources / "cell_qc_summary.csv").is_file():
        qc = pd.read_csv(summary, dtype={"sample_id": str}, keep_default_na=False)
        if not qc["sample_id"].is_unique:
            raise ValueError("The cell QC summary contains duplicate sample IDs.")
        expected = qc.set_index("sample_id")["cells_retained"]
        observed = sample_qc.groupby("sample_id")["n_cells"].sum()
        if not set(observed.index).issubset(expected.index) or not (
            observed.reindex(expected.index, fill_value=0) == expected
        ).all():
            raise ValueError("The cell QC summary does not match the analysis sample cell counts.")
        flagged = int(qc["status"].ne("PASS").sum())
        if flagged:
            warnings.append(f"{flagged} sample(s) flagged")
        total = int(qc["cells_before"].sum())
        retained = int(qc["cells_retained"].sum())
        sections.append(f"{retained:,} of {total:,} audited cells retained. "
                        f"{flagged} of {len(qc)} samples flagged for review.")
        sections.append(_table(
            ("Sample", "Status", "Cells retained", "Retention", "Minimum",
             "Median mitochondrial %", "Predicted doublet %"),
            (
                (
                    row["sample_id"], row["status"], row["cells_retained"],
                    f"{float(row['retention_fraction']):.1%}", f"{float(row['min_retention']):.1%}",
                    row["median_pct_mito"] or "Unavailable",
                    f"{float(row['predicted_doublet_fraction']):.1%}"
                    if row.get("predicted_doublet_fraction") else "Unavailable",
                )
                for _, row in qc.iterrows()
            ),
        ))
    else:
        sections.append("Upstream cell filtering summary was not supplied.")
    if (sources / "cell_qc_thresholds.pdf").is_file():
        sections.append("[Open cell quality threshold plots (PDF)](sources/cell_qc_thresholds.pdf)")
    overview = f"**Quality review:** {', '.join(warnings)}. [See checks](#quality-checks)." if warnings else ""
    return overview, "\n\n".join(sections)


def render_scientific_report(
    results_dir: Path,
    outdir: Path,
    *,
    pathways_dir: Path | None = None,
    tf_dir: Path | None = None,
    trace: Path | None = None,
    study_context: str = "",
    quarto: str = "quarto",
) -> Path:
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    executable = shutil.which(quarto)
    if executable is None:
        raise ValueError("Quarto is required. Install it or provide --quarto.")
    quarto_version = subprocess.run(
        [executable, "--version"], check=True, capture_output=True, text=True
    ).stdout.strip()
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".scientific-report-", dir=outdir.parent) as staging:
        bundle = Path(staging).resolve() / "bundle"
        sources = bundle / "sources"
        sources.mkdir(parents=True)
        for name in ("run_summary.json", "differential_expression.csv", "sample_qc.csv",
                     "differential_expression_designs.csv", "pseudobulk_samples.tsv"):
            shutil.copyfile(results_dir / name, sources / name)
        for name in OPTIONAL_EVIDENCE:
            if (results_dir / name).is_file():
                shutil.copyfile(results_dir / name, sources / name)

        run = _json(sources / "run_summary.json")
        comparison = run["differential_expression"]
        design_rows = comparison.get("designs", [])
        fitted = [row["cell_type"] for row in design_rows if row["status"] == "READY"]
        de = sources / "differential_expression.csv"
        digest = _digest(de)
        gene_hit = {}
        if fitted:
            genes = pd.read_csv(de, dtype={"gene_id": str}, keep_default_na=False)
            genes = genes.loc[genes["status"].eq("READY")]
            gene_hit = _top_hit(genes, "gene_id", "log2FoldChange", "padj", "adjusted p")
        pathway_hit, tf_hit, method_notes = {}, {}, []
        if pathways_dir is not None:
            data, meta = _copy_interpretation(pathways_dir, sources, "pathway_enrichment.csv",
                                              "pathway_summary.json", digest)
            pathway_hit = _top_hit(data, "pathway", "normalized_enrichment_score", "fdr_q_value", "q")
            method_notes.append(
                f"- GSEApy {_text(meta['gseapy'])} with {_text(meta['library_version'])}. "
                f"{meta['permutations']:,} permutations and seed {meta['seed']}. "
                "Permutation false discovery rates apply within each cell type."
            )
        if tf_dir is not None:
            data, meta = _copy_interpretation(tf_dir, sources, "tf_activity.csv",
                                              "tf_activity_summary.json", digest)
            tf_hit = _top_hit(data, "regulator", "activity_score", "adjusted_p_value", "adjusted p")
            method_notes.append(
                f"- Decoupler {_text(meta['decoupler'])} with {_text(meta['network_version'])}. "
                f"At least {meta['min_targets']} matched targets per regulator. "
                "Activity is inferred from target-gene responses. Adjusted p-values apply "
                "within each cell type."
            )
        reference, test = comparison["reference_condition"], comparison["test_condition"]
        contrast = f"{_text(test)} vs {_text(reference)}" if reference and test else "Counts only"
        findings = _table(
            ("Cell type", "Top gene", "Top pathway", "Top regulator"),
            (
                (name, gene_hit.get(name, "Unavailable"), pathway_hit.get(name, "Unavailable"),
                 tf_hit.get(name, "Unavailable"))
                for name in sorted(fitted)
            ),
        ) if fitted else "No cell type has a fitted comparison in this run."

        execution = "No execution trace was supplied."
        if trace is not None:
            stored_trace = sources / "nextflow_trace.tsv"
            shutil.copyfile(trace, stored_trace)
            tasks = pd.read_csv(stored_trace, sep="\t", keep_default_na=False)
            execution = _table(
                ("Task", "Status", "Elapsed", "Peak memory"),
                ((row["name"], row["status"], row.get("realtime", "Unavailable"),
                  row.get("peak_rss", "Unavailable")) for _, row in tasks.iterrows()),
            )
        sample_qc = pd.read_csv(
            sources / "sample_qc.csv", keep_default_na=False,
            dtype={key: str for key in ("sample_id", "donor_id", "condition", "cell_type")},
        )
        composition = _composition(sample_qc, sources)
        quality_overview, quality_detail = _quality(sources, sample_qc)
        design = _table(
            ("Cell type", "Model status", "Design", "Reference donors", "Test donors", "Reason"),
            (
                (row["cell_type"], row["status"], row["design"], row["n_donors_reference"],
                 row["n_donors_test"], row["reason"])
                for row in design_rows
            ),
        ) if design_rows else ""
        hashes = {file.name: _digest(file) for file in sorted(sources.iterdir())}
        (bundle / "report_manifest.json").write_text(
            json.dumps({"quarto_version": quarto_version, "source_sha256": hashes}, indent=2) + "\n",
            encoding="utf-8",
        )
        links = "\n".join(
            f"- [{name}](sources/{name}){{data-external=\"1\"}}" for name in hashes
        )
        pieces = [
            HEADER, "## Findings", f"**{contrast}**",
            f"{len(fitted)} fitted cell types across {run['sample_count']:,} samples.",
            _text(study_context), quality_overview, findings,
            (
                "Top rows are ordered by adjusted evidence, then by absolute score. Positive scores "
                "favor the test condition. Gene effects are log2 fold changes. Pathway effects are "
                "normalized enrichment scores. Zero p-values reflect numerical precision and zero "
                "GSEA q-values reflect the finite permutation estimate."
            ),
            "## Quality checks", quality_detail, "## Cell composition",
            (
                "Mean cell-type proportions across donor-condition pairs with retained cells, with "
                "each donor weighted equally within a condition. These are descriptive proportions."
            ),
            composition, "## Methods and provenance",
            (
                f"Raw count layer **{_text(run['raw_layer'])}**. Minimum "
                f"**{run['min_cells_per_sample']}** cells per sample and cell type and "
                f"**{run['min_donors_per_condition']}** donors per condition. "
                "PyDESeq2 adjusts gene-level p-values within each cell type."
            ),
            design,
            "\n".join(method_notes),
            _table(("Software", "Version"), [*sorted(run["software"].items()),
                                             ("Quarto", quarto_version)]),
            "## Execution and cost",
            f"Quality-control backend: **{_text(run.get('qc_backend', 'Unavailable'))}**.",
            execution, "No cloud billing data is attached to this report.",
            "## Source files", "[Report source manifest](report_manifest.json){data-external=\"1\"}",
            links,
        ]
        (bundle / "report.qmd").write_text("\n\n".join(filter(None, pieces)) + "\n", encoding="utf-8")
        subprocess.run([executable, "render", "report.qmd", "--to", "html"], cwd=bundle, check=True)
        if not (bundle / "report.html").is_file():
            raise ValueError("Quarto did not produce report.html.")
        bundle.rename(outdir.resolve())
    return outdir / "report.html"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--pathways-dir", type=Path)
    parser.add_argument("--tf-dir", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--study-context", default="")
    parser.add_argument("--quarto", default="quarto")
    try:
        print(render_scientific_report(**vars(parser.parse_args())))
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
