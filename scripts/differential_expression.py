"""Run donor-level differential expression on pseudo-bulk raw counts."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from formulaic import model_matrix
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
from scipy import sparse


@dataclass(frozen=True)
class Design:
    formula: str
    metadata: pd.DataFrame
    mode: str
    paired_donor_count: int
    excluded_incomplete_donor_count: int
    matrix_rank: int
    status: str = "READY"
    reason: str = ""


def _build_design(
    metadata: pd.DataFrame,
    reference_condition: str,
    test_condition: str,
    min_donors_per_condition: int,
) -> Design:
    observed_conditions = set(metadata["condition"].astype(str))
    requested_conditions = {reference_condition, test_condition}
    if reference_condition == test_condition:
        raise ValueError("Reference and test conditions must be different.")
    if observed_conditions != requested_conditions:
        donor_counts = metadata.groupby("condition", observed=True)["donor_id"].nunique()
        counts_by_condition = ", ".join(
            f"{condition}={int(donor_counts.get(condition, 0))}"
            for condition in (reference_condition, test_condition)
        )
        return Design(
            formula="",
            metadata=metadata,
            mode="independent",
            paired_donor_count=0,
            excluded_incomplete_donor_count=0,
            matrix_rank=0,
            status="INSUFFICIENT_DONORS",
            reason=(
                "The cell type does not contain both requested conditions "
                f"after pseudo-bulk QC (observed donors: {counts_by_condition})."
            ),
        )

    metadata = metadata.copy()
    metadata["condition"] = pd.Categorical(
        metadata["condition"], categories=[reference_condition, test_condition]
    )

    donor_conditions = metadata.groupby("donor_id", observed=True)["condition"].agg(
        lambda values: set(values.astype(str))
    )
    paired_donors = {
        donor_id
        for donor_id, conditions in donor_conditions.items()
        if conditions == requested_conditions
    }
    donors_in_both_conditions = {
        donor_id
        for donor_id, conditions in donor_conditions.items()
        if reference_condition in conditions and test_condition in conditions
    }

    if donors_in_both_conditions and donors_in_both_conditions != set(donor_conditions.index):
        metadata = metadata.loc[metadata["donor_id"].isin(paired_donors)].copy()
        excluded_incomplete_donor_count = len(donor_conditions) - len(paired_donors)
        mode = "paired"
    elif paired_donors:
        excluded_incomplete_donor_count = 0
        mode = "paired"
    else:
        excluded_incomplete_donor_count = 0
        mode = "independent"

    donor_counts = metadata.groupby("condition", observed=True)["donor_id"].nunique()
    insufficient_conditions = {
        condition: int(donor_counts.get(condition, 0))
        for condition in (reference_condition, test_condition)
        if donor_counts.get(condition, 0) < min_donors_per_condition
    }
    if insufficient_conditions:
        details = ", ".join(
            f"{condition}={count}" for condition, count in insufficient_conditions.items()
        )
        return Design(
            formula="",
            metadata=metadata,
            mode=mode,
            paired_donor_count=len(paired_donors),
            excluded_incomplete_donor_count=excluded_incomplete_donor_count,
            matrix_rank=0,
            status="INSUFFICIENT_DONORS",
            reason=(
                "Too few donors remain after pairing and QC "
                f"(minimum {min_donors_per_condition} per condition, observed {details})."
            ),
        )

    formula = "~ donor_id + condition" if mode == "paired" else "~ condition"
    batch_values = metadata["batch"].astype(str)
    batch_varies_within_donor = metadata.groupby("donor_id", observed=True)["batch"].nunique().gt(1).any()
    if mode == "independent" and batch_values.nunique() > 1:
        if batch_values.str.contains(";", regex=False).any():
            raise ValueError(
                "Cannot adjust independent-condition analysis for batch because a donor-level "
                "pseudo-bulk combines multiple batches."
            )
        formula = "~ batch + condition"
    elif mode == "paired" and batch_varies_within_donor:
        if batch_values.str.contains(";", regex=False).any():
            raise ValueError(
                "Cannot adjust paired analysis for batch because a donor-level pseudo-bulk "
                "combines multiple batches."
            )
        formula = "~ donor_id + batch + condition"

    design_matrix = model_matrix(formula, metadata, output="pandas")
    matrix_rank = int(np.linalg.matrix_rank(design_matrix.to_numpy(dtype=float)))
    if matrix_rank < design_matrix.shape[1]:
        return Design(
            formula=formula,
            metadata=metadata,
            mode=mode,
            paired_donor_count=len(paired_donors),
            excluded_incomplete_donor_count=excluded_incomplete_donor_count,
            matrix_rank=matrix_rank,
            status="NOT_ESTIMABLE",
            reason="The design matrix is rank-deficient because one or more model terms are confounded.",
        )
    if design_matrix.shape[0] <= matrix_rank:
        return Design(
            formula=formula,
            metadata=metadata,
            mode=mode,
            paired_donor_count=len(paired_donors),
            excluded_incomplete_donor_count=excluded_incomplete_donor_count,
            matrix_rank=matrix_rank,
            status="NOT_ESTIMABLE",
            reason="The design matrix has no residual degrees of freedom.",
        )

    return Design(
        formula=formula,
        metadata=metadata,
        mode=mode,
        paired_donor_count=len(paired_donors),
        excluded_incomplete_donor_count=excluded_incomplete_donor_count,
        matrix_rank=matrix_rank,
    )


def run_differential_expression(
    count_matrix: sparse.spmatrix,
    feature_ids: list[str],
    sample_metadata: pd.DataFrame,
    reference_condition: str,
    test_condition: str,
    min_donors_per_condition: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit one two-condition PyDESeq2 model for each eligible cell type."""
    if not reference_condition or not test_condition:
        raise ValueError("Both reference_condition and test_condition are required.")
    if min_donors_per_condition < 2:
        raise ValueError("Differential expression requires at least two donors per condition.")

    result_rows: list[pd.DataFrame] = []
    design_rows: list[dict[str, object]] = []
    inference = DefaultInference(n_cpus=1)

    for cell_type in sorted(sample_metadata["cell_type"].unique()):
        cell_type_indices = np.flatnonzero(sample_metadata["cell_type"].to_numpy() == cell_type)
        cell_type_metadata = sample_metadata.iloc[cell_type_indices].copy()

        design = _build_design(
            cell_type_metadata,
            reference_condition,
            test_condition,
            min_donors_per_condition,
        )

        if design.status != "READY":
            donor_counts = design.metadata.groupby("condition", observed=True)["donor_id"].nunique()
            design_rows.append(
                {
                    "cell_type": cell_type,
                    "design": design.formula,
                    "mode": design.mode,
                    "n_samples": len(design.metadata),
                    "n_donors_reference": int(donor_counts.get(reference_condition, 0)),
                    "n_donors_test": int(donor_counts.get(test_condition, 0)),
                    "n_paired_donors": design.paired_donor_count,
                    "n_excluded_incomplete_donors": design.excluded_incomplete_donor_count,
                    "design_matrix_rank": design.matrix_rank,
                    "status": design.status,
                    "reason": design.reason,
                }
            )
            continue

        metadata_by_sample = design.metadata.set_index("pseudobulk_id")
        retained_ids = metadata_by_sample.index
        retained_indices = sample_metadata.index[
            sample_metadata["pseudobulk_id"].isin(retained_ids)
            & (sample_metadata["cell_type"] == cell_type)
        ].to_numpy()
        counts = count_matrix[:, retained_indices].T
        counts_array = counts.toarray() if sparse.issparse(counts) else np.asarray(counts)
        counts_by_sample = pd.DataFrame(
            counts_array,
            index=sample_metadata.iloc[retained_indices]["pseudobulk_id"].astype(str),
            columns=feature_ids,
        )
        counts_by_sample = counts_by_sample.loc[:, counts_by_sample.sum(axis=0) > 0]
        if counts_by_sample.shape[1] == 0:
            raise ValueError(f"Cell type {cell_type!r} has no non-zero genes after QC.")

        model_metadata = metadata_by_sample.reindex(counts_by_sample.index)
        model_metadata = model_metadata[["donor_id", "condition", "batch"]]
        model_metadata["condition"] = pd.Categorical(
            model_metadata["condition"], categories=[reference_condition, test_condition]
        )

        try:
            dataset = DeseqDataSet(
                counts=counts_by_sample,
                metadata=model_metadata,
                design=design.formula,
                refit_cooks=True,
                inference=inference,
                quiet=True,
            )
            dataset.deseq2()
            statistics = DeseqStats(
                dataset,
                contrast=["condition", test_condition, reference_condition],
                inference=inference,
                quiet=True,
            )
            statistics.summary()
        except (ArithmeticError, KeyError, ValueError, RuntimeError) as error:
            raise RuntimeError(
                f"PyDESeq2 failed for cell type {cell_type!r} with design {design.formula!r}: {error}"
            ) from error

        cell_results = statistics.results_df.reset_index(names="gene_id")
        cell_results["cell_type"] = cell_type
        cell_results["reference_condition"] = reference_condition
        cell_results["test_condition"] = test_condition
        cell_results["design"] = design.formula
        cell_results["n_samples"] = len(model_metadata)
        cell_results["status"] = "READY"
        cell_results["reason"] = ""
        cell_results["n_donors_reference"] = int(
            model_metadata.loc[model_metadata["condition"] == reference_condition, "donor_id"].nunique()
        )
        cell_results["n_donors_test"] = int(
            model_metadata.loc[model_metadata["condition"] == test_condition, "donor_id"].nunique()
        )
        result_rows.append(cell_results)
        design_rows.append(
            {
                "cell_type": cell_type,
                "design": design.formula,
                "mode": design.mode,
                "n_samples": len(model_metadata),
                "n_donors_reference": cell_results["n_donors_reference"].iloc[0],
                "n_donors_test": cell_results["n_donors_test"].iloc[0],
                "n_paired_donors": design.paired_donor_count,
                "n_excluded_incomplete_donors": design.excluded_incomplete_donor_count,
                "design_matrix_rank": design.matrix_rank,
                "status": "READY",
                "reason": "",
            }
        )

    if result_rows:
        results = pd.concat(result_rows, ignore_index=True)
        results = results.sort_values(["cell_type", "padj", "gene_id"], na_position="last")
    else:
        results = pd.DataFrame(
            columns=[
                "gene_id",
                "baseMean",
                "log2FoldChange",
                "lfcSE",
                "stat",
                "pvalue",
                "padj",
                "cell_type",
                "reference_condition",
                "test_condition",
                "design",
                "n_samples",
                "n_donors_reference",
                "n_donors_test",
                "status",
                "reason",
            ]
        )
    return results, pd.DataFrame(
        design_rows,
        columns=[
            "cell_type",
            "design",
            "mode",
            "n_samples",
            "n_donors_reference",
            "n_donors_test",
            "n_paired_donors",
            "n_excluded_incomplete_donors",
            "design_matrix_rank",
            "status",
            "reason",
        ],
    )
