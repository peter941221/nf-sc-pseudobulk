"""Run preranked gene set enrichment on fitted cell-type contrasts."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from scripts.interpret_expression import read_pinned_reference, read_wald_ranks

RESULT_COLUMNS = {
    "Term": "pathway", "ES": "enrichment_score", "NES": "normalized_enrichment_score",
    "NOM p-val": "nominal_p_value", "FDR q-val": "fdr_q_value", "Lead_genes": "leading_edge_genes",
}


def parse_gmt(content: bytes) -> dict[str, list[str]]:
    sets = {}
    for number, line in enumerate(content.decode("utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split("\t")]
        if len(fields) < 3 or not fields[0] or not all(fields[2:]) or fields[0] in sets:
            raise ValueError(f"Invalid or duplicate gene set on GMT line {number}.")
        sets[fields[0]] = list(dict.fromkeys(fields[2:]))
    if not sets:
        raise ValueError("The GMT file contains no gene sets.")
    return sets


def enrich_pathways(
    differential_expression: Path,
    gmt: Path,
    gmt_sha256: str,
    library_version: str,
    outdir: Path,
    *,
    min_size: int = 15,
    max_size: int = 500,
    permutations: int = 1000,
    seed: int = 0,
) -> Path:
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    if not library_version.strip() or not 2 <= min_size <= max_size or permutations < 1:
        raise ValueError("Provide a library version, 2 <= min_size <= max_size and permutations > 0.")
    if not 0 <= seed < 2**32:
        raise ValueError("Seed must be between 0 and 2**32 - 1.")
    sets = parse_gmt(read_pinned_reference(gmt, gmt_sha256))
    ranks, contrast, input_sha256 = read_wald_ranks(differential_expression)
    import gseapy

    results = []
    cells = []
    for cell_type, rank in ranks.items():
        universe = set(rank.index)
        matched = {name: sorted(universe.intersection(genes)) for name, genes in sets.items()}
        eligible = {
            name: genes for name, genes in matched.items()
            if min_size <= len(genes) <= max_size and len(genes) < len(rank)
        }
        status = "READY"
        if rank.nunique() < 2:
            status = "INSUFFICIENT_RANK_VARIATION"
        elif not eligible:
            status = "NO_ELIGIBLE_GENE_SETS"
        else:
            run = gseapy.prerank(
                rnk=rank.reset_index(),
                gene_sets=eligible,
                min_size=min_size,
                max_size=max_size,
                permutation_num=permutations,
                threads=1,
                seed=seed,
                ascending=None,
                outdir=None,
                no_plot=True,
            )
            table = run.res2d[list(RESULT_COLUMNS)].rename(columns=RESULT_COLUMNS)
            table.insert(0, "cell_type", cell_type)
            table.insert(2, "matched_genes", table["pathway"].map(
                {name: len(genes) for name, genes in eligible.items()}
            ))
            results.append(table)
        cells.append({
            "cell_type": cell_type,
            "status": status,
            "ranked_genes": len(rank),
            "tied_ranks": int(rank.duplicated().sum()),
            "eligible_pathways": len(eligible),
        })

    columns = ["cell_type", "pathway", "matched_genes", *list(RESULT_COLUMNS.values())[1:]]
    table = pd.concat(results, ignore_index=True) if results else pd.DataFrame(columns=columns)
    if results:
        for name in ("fdr_q_value", "nominal_p_value"):
            table[name] = pd.to_numeric(table[name])
        table = table.sort_values(["cell_type", "fdr_q_value", "nominal_p_value", "pathway"])
    summary = {
        **contrast,
        "differential_expression_sha256": input_sha256,
        "library_version": library_version,
        "gmt_sha256": gmt_sha256.lower(),
        "gmt_gene_sets": len(sets),
        "gseapy": version("gseapy"),
        "rank_statistic": "signed Wald stat; descending, gene ID ascending for ties",
        "multiple_testing": "GSEA permutation FDR within each cell type",
        "min_size": min_size,
        "max_size": max_size,
        "permutations": permutations,
        "seed": seed,
        "cell_types": cells,
    }
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pathways-", dir=outdir.parent) as staging:
        artifacts = Path(staging) / "pathways"
        artifacts.mkdir()
        table.to_csv(artifacts / "pathway_enrichment.csv", index=False)
        (artifacts / "pathway_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        artifacts.rename(outdir)
    return outdir / "pathway_enrichment.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--differential-expression", type=Path, required=True)
    parser.add_argument("--gmt", type=Path, required=True)
    parser.add_argument("--gmt-sha256", required=True)
    parser.add_argument("--library-version", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--min-size", type=int, default=15)
    parser.add_argument("--max-size", type=int, default=500)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    try:
        print(enrich_pathways(**vars(parser.parse_args())))
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
