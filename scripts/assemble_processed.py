"""Package verified cell annotations, quality control, and pseudo-bulk counts."""

from __future__ import annotations

import argparse
import json
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread

from scripts.pseudobulk import _validate_counts

CELL_KEY = ["sample_id", "barcode"]
GROUP_KEY = ["donor_id", "condition", "cell_type"]
SAMPLE_GROUP = ["sample_id", *GROUP_KEY, "batch"]
QC_FIELDS = ["total_counts", "detected_genes", "pct_mito", "retained", "reason"]


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _join_qc(data: ad.AnnData, counts, path: Path) -> None:
    audit = pd.read_csv(path, dtype=str, keep_default_na=False).set_index(
        CELL_KEY, verify_integrity=True
    )
    if not audit["retained"].isin(["True", "False"]).all():
        raise ValueError("Cell QC audit retained values must be True or False.")
    audit = audit.loc[audit["retained"].eq("True")]
    keys = pd.MultiIndex.from_frame(data.obs[CELL_KEY].astype(str))
    if not keys.is_unique or len(audit) != len(keys) or not keys.isin(audit.index).all():
        raise ValueError("Retained cell QC audit keys must exactly match the annotated cells.")
    audit = audit.reindex(keys)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    detections = np.asarray((counts > 0).sum(axis=1)).ravel()
    if not (
        np.array_equal(totals, pd.to_numeric(audit["total_counts"]))
        and np.array_equal(detections, pd.to_numeric(audit["detected_genes"]))
    ):
        raise ValueError("Cell QC totals or detected genes disagree with the raw counts.")
    fields = [*QC_FIELDS, *(key for key in ("doublet_score", "predicted_doublet") if key in audit)]
    for name in fields:
        if name in {"retained", "predicted_doublet"}:
            if not audit[name].isin(["True", "False", ""]).all():
                raise ValueError(f"Invalid cell QC flag in {name!r}.")
            values = audit[name].map({"True": True, "False": False}).astype("boolean")
        elif name == "reason":
            values = audit[name]
        else:
            values = pd.to_numeric(audit[name].mask(audit[name].eq("")))
        data.obs[f"qc_{name}"] = values.array


def _pseudobulk(data: ad.AnnData, counts, files: dict, summary: dict) -> dict:
    genes = pd.read_csv(files["pseudobulk_features.tsv"], sep="\t", dtype=str, keep_default_na=False)
    columns = pd.read_csv(files["pseudobulk_samples.tsv"], sep="\t", keep_default_na=False, dtype={
        key: str for key in (*GROUP_KEY, "pseudobulk_id", "batch", "sample_ids", "batches")
    })
    alignment = data.var_names.get_indexer(genes["gene_id"])
    if len(alignment) != data.n_vars or (alignment < 0).any() or not genes["gene_id"].is_unique:
        raise ValueError("Pseudo-bulk features must exactly match the annotated feature IDs.")
    if not columns["pseudobulk_id"].is_unique or columns.duplicated(GROUP_KEY).any():
        raise ValueError("Pseudo-bulk columns must have unique IDs and donor groups.")
    matrix = _validate_counts(mmread(files["pseudobulk_counts.mtx"]), "pseudo-bulk", "counts")
    if matrix.shape != (data.n_vars, len(columns)) or summary["pseudobulk_count"] != len(columns):
        raise ValueError("Pseudo-bulk counts do not match the feature and column tables.")

    cells = data.obs[SAMPLE_GROUP].astype(str)
    sample_sizes = cells.value_counts(sort=False)
    allowed = sample_sizes[sample_sizes >= summary["min_cells_per_sample"]].index
    group_support = allowed.to_frame(index=False)[GROUP_KEY].drop_duplicates()
    donor_support = group_support.groupby(["cell_type", "condition"])["donor_id"].nunique()
    design = pd.read_csv(files["batch_condition.csv"], dtype=str, keep_default_na=False)
    if not cells["condition"].isin(design["condition"]).all():
        raise ValueError("Annotated conditions disagree with the pseudo-bulk batch table.")
    donor_support = donor_support.unstack(fill_value=0).reindex(
        columns=design["condition"].unique(), fill_value=0,
    )
    passing = donor_support.index[
        donor_support.ge(summary["min_donors_per_condition"]).all(axis=1)
    ]
    expected_groups = pd.MultiIndex.from_frame(
        group_support.loc[group_support["cell_type"].isin(passing)]
    )
    eligible = pd.MultiIndex.from_frame(cells).isin(allowed)
    groups = pd.MultiIndex.from_frame(columns[GROUP_KEY])
    if len(expected_groups) != len(groups) or not groups.isin(expected_groups).all():
        raise ValueError("Pseudo-bulk columns disagree with the sample and donor eligibility gates.")
    cell_groups = groups.get_indexer(pd.MultiIndex.from_frame(cells[GROUP_KEY]))
    included = eligible & (cell_groups >= 0)
    memberships = sparse.csr_matrix(
        (np.ones(included.sum(), dtype=np.int64), (cell_groups[included], np.flatnonzero(included))),
        shape=(len(columns), data.n_obs),
    )
    expected = memberships @ sparse.csr_matrix(counts[:, alignment])
    if (expected.T != sparse.csr_matrix(matrix)).nnz or not np.array_equal(
        np.asarray(memberships.sum(axis=1)).ravel(), columns["n_cells"]
    ):
        raise ValueError("Pseudo-bulk counts or cell totals disagree with the annotated cells.")
    support = cells.loc[included].assign(group=cell_groups[included])
    for key, table_key in (("sample_id", "sample_ids"), ("batch", "batches")):
        by_group = support.groupby("group")[key].agg(lambda names: ";".join(sorted(set(names))))
        if not np.array_equal(by_group.reindex(columns.index).to_numpy(), columns[table_key]):
            raise ValueError(f"Pseudo-bulk column {table_key!r} disagrees with the annotated cells.")
    return {
        "counts": sparse.csr_matrix(matrix), "feature_ids": genes["gene_id"].to_numpy(dtype=str),
        "columns": columns.set_index("pseudobulk_id"), "orientation": "features by pseudo-bulk ID",
    }


def assemble_processed(
    annotated_dir: Path, qc_dir: Path, analysis_dir: Path, outdir: Path,
) -> Path:
    if outdir.exists():
        raise ValueError(f"Output directory already exists: {outdir}")
    annotated = annotated_dir / "annotated.h5ad"
    annotation_file = annotated_dir / "annotation_summary.json"
    audit = qc_dir / "cell_qc.csv"
    qc_summary = qc_dir / "cell_qc_summary.csv"
    files = {name: analysis_dir / name for name in (
        "pseudobulk_counts.mtx", "pseudobulk_features.tsv", "pseudobulk_samples.tsv",
        "batch_condition.csv", "run_summary.json",
    )}
    summary = json.loads(files["run_summary.json"].read_text("utf-8"))
    annotation = json.loads(annotation_file.read_text("utf-8"))
    data = ad.read_h5ad(annotated)
    if not data.n_obs or not data.n_vars or not data.obs_names.is_unique or not data.var_names.is_unique:
        raise ValueError("Input needs unique, nonempty cell and feature axes.")
    for name in (*CELL_KEY, *GROUP_KEY, "batch", "predicted_cell_type"):
        if data.obs[name].isna().any() or data.obs[name].astype(str).str.strip().eq("").any():
            raise ValueError(f"Annotated cells need complete {name!r} values.")
    scores = pd.to_numeric(data.obs["annotation_score"])
    low_confidence = scores < annotation["min_score"]
    if annotation["cells"] != data.n_obs or not scores.between(0, 1).all() or not np.array_equal(
        low_confidence.to_numpy(), data.obs["annotation_low_confidence"].to_numpy()
    ) or int(low_confidence.sum()) != annotation["low_confidence_cells"]:
        raise ValueError("Annotation confidence fields disagree with the annotation summary.")
    latent = np.asarray(data.obsm["X_scvi"])
    if latent.ndim != 2 or not latent.shape[1] or not np.isfinite(latent).all():
        raise ValueError("X_scvi must contain finite latent coordinates for every cell.")
    integration = data.uns["batch_integration"]
    if "scvi" not in integration:
        raise ValueError("Input needs the scVI integration provenance.")
    if summary["raw_layer"] != "counts":
        raise ValueError("Pseudo-bulk analysis must use the annotated raw counts layer.")
    counts = _validate_counts(data.layers["counts"], annotated.name, "counts")
    _join_qc(data, counts, audit)
    qc_samples = pd.read_csv(qc_summary, dtype={"sample_id": str}, keep_default_na=False).set_index(
        "sample_id", verify_integrity=True,
    )
    sample_sizes = data.obs["sample_id"].astype(str).value_counts()
    if not sample_sizes.index.isin(qc_samples.index).all() or not np.array_equal(
        sample_sizes.reindex(qc_samples.index, fill_value=0), qc_samples["cells_retained"],
    ):
        raise ValueError("Sample QC retention counts disagree with the annotated cells.")
    data.uns["pseudobulk"] = _pseudobulk(data, counts, files, summary)

    source_files = [annotated, annotation_file, audit, qc_summary, *files.values()]
    metadata = {
        "source_sha256": {path.name: _digest(path) for path in source_files},
        "annotation": annotation,
        # AnnData decodes integer provenance values as NumPy scalars.
        "batch_integration": json.loads(json.dumps(integration, default=np.generic.item)),
        "pseudobulk_run_summary": summary,
        "sample_qc": json.loads(qc_samples.reset_index().to_json(orient="records", double_precision=15)),
        "assembly_software": {package: version(package) for package in ("anndata", "pandas", "scipy")},
    }
    data.uns["processed_provenance_json"] = json.dumps(metadata, allow_nan=False, sort_keys=True)
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".processed-", dir=outdir.parent) as staging:
        output = Path(staging) / "output"
        output.mkdir()
        h5ad = output / "processed.h5ad"
        data.write_h5ad(h5ad, compression="gzip")
        (output / "processed_manifest.json").write_text(
            json.dumps({**metadata, "processed_sha256": _digest(h5ad)}, indent=2) + "\n",
            encoding="utf-8",
        )
        output.rename(outdir)
    return outdir / "processed.h5ad"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotated-dir", type=Path, required=True)
    parser.add_argument("--qc-dir", type=Path, required=True)
    parser.add_argument("--analysis-dir", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    try:
        print(assemble_processed(**vars(parser.parse_args())))
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
