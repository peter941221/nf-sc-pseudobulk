import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts.gpu_qc import CudaRowMetrics
from scripts.pseudobulk import _row_metrics


def test_cuda_qc_matches_cpu_for_sparse_counts() -> None:
    cupy = pytest.importorskip("cupy")
    try:
        device_count = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA is not available")
    if not device_count:
        pytest.skip("No CUDA device is available")

    # Duplicate gene entries and an explicit zero exercise sparse row semantics.
    matrix = csr_matrix(([2, 3, 0, 7], [0, 0, 1, 2], [0, 3, 3, 4]), shape=(3, 3))
    cuda = CudaRowMetrics()
    for mask in (np.array([True, False, True]), np.zeros(3, dtype=bool)):
        expected = _row_metrics(matrix, mask)
        actual = _row_metrics(matrix, mask, cuda)
        for cpu_values, gpu_values in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(cpu_values, gpu_values)
