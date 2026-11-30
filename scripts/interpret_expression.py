"""Read the signed Wald statistics used to interpret fitted expression contrasts."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd


def read_pinned_reference(path: Path, expected_digest: str) -> bytes:
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected_digest.lower():
        raise ValueError(f"Reference SHA-256 mismatch for {path.name}.")
    return content


def read_wald_ranks(path: Path) -> tuple[dict[str, pd.Series], dict[str, str], str]:
    content = path.read_bytes()
    table = pd.read_csv(
        BytesIO(content),
        dtype={
            name: str
            for name in ("gene_id", "cell_type", "reference_condition", "test_condition", "status")
        },
        keep_default_na=False,
        na_values={"stat": ["", "NA", "NaN", "nan"]},
    )
    required = {"gene_id", "cell_type", "stat", "reference_condition", "test_condition", "status"}
    if missing := required.difference(table.columns):
        raise ValueError(f"Missing differential expression columns: {', '.join(sorted(missing))}.")
    ready = table.loc[table["status"].eq("READY")]
    if ready.empty:
        raise ValueError("Differential expression contains no fitted cell types.")
    contrast_columns = ["reference_condition", "test_condition"]
    contrasts = ready[contrast_columns].drop_duplicates()
    if len(contrasts) != 1 or contrasts.iloc[0].str.strip().eq("").any():
        raise ValueError("Provide a single fitted contrast with named reference and test conditions.")
    if ready[["cell_type", "gene_id"]].apply(lambda col: col.str.strip().eq("")).any().any():
        raise ValueError("Fitted rows need nonempty cell types and gene IDs.")
    if ready.duplicated(["cell_type", "gene_id"]).any():
        raise ValueError("Fitted rows must have unique gene IDs within each cell type.")
    ranked = {}
    for cell_type, group in ready.groupby("cell_type", sort=True):
        scores = pd.to_numeric(group["stat"], errors="raise")
        ranking = group.loc[np.isfinite(scores), ["gene_id"]].copy()
        ranking["stat"] = scores
        ranking = ranking.sort_values(["stat", "gene_id"], ascending=[False, True])
        ranked[cell_type] = ranking.set_index("gene_id")["stat"]
    return ranked, contrasts.iloc[0].to_dict(), sha256(content).hexdigest()
