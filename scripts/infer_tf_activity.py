"""Infer differential transcription factor activity from signed target networks."""

from __future__ import annotations

import argparse
import json
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t

from scripts.interpret_expression import read_pinned_reference, read_wald_ranks

RESULT_COLUMNS = [
    "cell_type", "regulator", "matched_targets", "activity_score", "p_value", "adjusted_p_value"
]


def parse_network(content: bytes) -> pd.DataFrame:
    network = pd.read_csv(
        BytesIO(content), dtype={"source": str, "target": str}, keep_default_na=False
    )
    columns = ["source", "target", "weight"]
    if not set(columns).issubset(network.columns):
        raise ValueError("The regulator network needs source, target and weight columns.")
    network = network[columns].copy()
    for column in ("source", "target"):
        network[column] = network[column].str.strip()
    network["weight"] = pd.to_numeric(network["weight"], errors="raise")
    if (
        network.empty
        or network[["source", "target"]].eq("").any().any()
        or not np.isfinite(network["weight"]).all()
        or network["weight"].eq(0).any()
    ):
        raise ValueError("Network edges need named sources, targets and finite nonzero weights.")
    if network.duplicated(["source", "target"]).any():
        raise ValueError("Regulator network contains duplicate source-target pairs.")
    return network.sort_values(["source", "target"])


def infer_tf_activity(
    differential_expression: Path,
    network: Path,
    network_sha256: str,
    network_version: str,
    outdir: Path,
    *,
    min_targets: int = 5,
) -> Path:
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    if not network_version.strip() or min_targets < 2:
        raise ValueError("Provide a network version and at least two targets per regulator.")
    edges = parse_network(read_pinned_reference(network, network_sha256))
    ranks, contrast, input_sha256 = read_wald_ranks(differential_expression)
    import decoupler as dc

    results = []
    cells = []
    for cell_type, rank in ranks.items():
        matched = edges.loc[edges["target"].isin(rank.index)]
        coverage = matched.groupby("source")["weight"].agg(["size", "nunique"])
        # For a regulator that targets every gene, its predictor still needs nonconstant weights.
        coverage = coverage.loc[
            coverage["size"].ge(min_targets)
            & (coverage["size"].lt(len(rank)) | coverage["nunique"].gt(1))
        ]
        status = "READY"
        if len(rank) < 3 or rank.nunique() < 2:
            status = "INSUFFICIENT_RANK_VARIATION"
        elif coverage.empty:
            status = "NO_ELIGIBLE_REGULATORS"
        else:
            eligible = matched.loc[matched["source"].isin(coverage.index)]
            activity, _ = dc.mt.ulm(
                data=rank.to_frame().T.set_axis([cell_type]),
                net=eligible,
                tmin=min_targets,
                empty=False,
            )
            scores = activity.iloc[0].to_numpy(dtype=np.float64)
            if not np.isfinite(scores).all():
                raise ValueError(f"Non-finite activity statistics for cell type {cell_type!r}.")
            # Decoupler returns float32 adjusted probabilities, which can underflow to zero.
            p_values = 2 * t.sf(np.abs(scores), df=len(rank) - 2)
            table = pd.DataFrame({
                "regulator": activity.columns,
                "matched_targets": coverage["size"].reindex(activity.columns).to_numpy(),
                "activity_score": scores,
                "p_value": p_values,
                "adjusted_p_value": false_discovery_control(p_values),
            })
            table.insert(0, "cell_type", cell_type)
            results.append(table)
        cells.append({
            "cell_type": cell_type,
            "ranked_genes": len(rank),
            "eligible_regulators": len(coverage),
            "status": status,
        })

    table = pd.concat(results, ignore_index=True) if results else pd.DataFrame(columns=RESULT_COLUMNS)
    table = table.sort_values(["cell_type", "adjusted_p_value", "regulator"])
    summary = {
        **contrast,
        "differential_expression_sha256": input_sha256,
        "network_version": network_version,
        "network_sha256": network_sha256.lower(),
        "network_edges": len(edges),
        "decoupler": version("decoupler"),
        "scipy": version("scipy"),
        "method": "univariate linear model (ULM) of signed Wald stat on target weights",
        "multiple_testing": "Benjamini-Hochberg across regulators within each cell type",
        "p_value_method": "Two-sided Student t with ranked_genes - 2 degrees of freedom, float64",
        "min_targets": min_targets,
        "cell_types": cells,
    }
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".tf-activity-", dir=outdir.parent) as staging:
        artifacts = Path(staging) / "tf"
        artifacts.mkdir()
        table.to_csv(artifacts / "tf_activity.csv", index=False)
        (artifacts / "tf_activity_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        artifacts.rename(outdir)
    return outdir / "tf_activity.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--differential-expression", type=Path, required=True)
    parser.add_argument("--network", type=Path, required=True)
    parser.add_argument("--network-sha256", required=True)
    parser.add_argument("--network-version", required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--min-targets", type=int, default=5)
    try:
        print(infer_tf_activity(**vars(parser.parse_args())))
    except (ImportError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
