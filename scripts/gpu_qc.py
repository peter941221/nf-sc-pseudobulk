"""CUDA reductions for three per-cell metrics on an integer CSR matrix."""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


class CudaRowMetrics:
    def __init__(self) -> None:
        try:
            import cupy
        except ImportError as error:
            raise RuntimeError("CUDA QC requires the project's gpu extra.") from error

        self.cupy = cupy
        try:
            device = cupy.cuda.Device()
            name = cupy.cuda.runtime.getDeviceProperties(device.id)["name"]
        except cupy.cuda.runtime.CUDARuntimeError as error:
            raise RuntimeError(f"CUDA QC could not initialize an NVIDIA device: {error}") from error
        self.device_name = name.decode()
        self.reduce_rows = cupy.ElementwiseKernel(
            "raw int64 values, raw int64 columns, raw int64 offsets, raw bool mito_mask",
            "int64 total, int64 genes, int64 mito",
            """
            total = genes = mito = 0;
            for (long long entry = offsets[i]; entry < offsets[i + 1]; ++entry) {
                const long long value = values[entry];
                total += value;
                genes += value > 0;
                if (mito_mask[columns[entry]]) {
                    mito += value;
                }
            }
            """,
            "nf_sc_qc_rows",
        )

    def __call__(
        self, matrix: csr_matrix, mitochondrial_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not matrix.has_canonical_format:
            matrix = matrix.copy()
            matrix.sum_duplicates()
        cp = self.cupy
        total, genes, mito = self.reduce_rows(
            cp.asarray(matrix.data, dtype=cp.int64),
            cp.asarray(matrix.indices, dtype=cp.int64),
            cp.asarray(matrix.indptr, dtype=cp.int64),
            cp.asarray(mitochondrial_mask, dtype=cp.bool_),
            size=matrix.shape[0],
        )
        return cp.asnumpy(total), cp.asnumpy(genes), cp.asnumpy(mito)
