"""Test ambiguity using both independent rank calculations and the small exact count."""

from itertools import combinations

import numpy as np

from ion_erasure.analysis.logical_bound import ranks, sample_bounds
from ion_erasure.circuits.fault_matrix import fault_matrix
from ion_erasure.codes.css import reduce_rows
from ion_erasure.experiment import ideal_memory


def test_three_flags() -> None:
    """Reproduce the exact three-flag coefficient of the distance-three surface code."""
    f = fault_matrix(ideal_memory("surface", "9_1_3", 3))
    idx = np.array(list(combinations(range(72), 3)))
    flags = np.zeros((len(idx), 72), bool)
    flags[np.arange(len(idx))[:, None], idx] = True
    assert ranks(f, flags).sum() == 1256


def test_multibit_rank() -> None:
    """Compare packed elimination to the binary rank difference on actual BB patterns."""
    f = fault_matrix(ideal_memory("bb", "72_12_6", 1))
    flags = np.random.default_rng(6).random((8, len(f.columns))) < 0.09
    for row, r in zip(flags, ranks(f, flags), strict=True):
        idx = np.unique(f.columns[row, :2])
        idx = idx[idx < f.checks.shape[1]]
        h = f.checks[:, idx].toarray()
        logical = f.logical[:, idx].toarray()
        assert r == len(reduce_rows(np.vstack((h, logical)))[1]) - len(reduce_rows(h)[1])
    assert sample_bounds(f, 1, 1, 5)[0] == 12
    assert sample_bounds(f, 0, 1, 5)[0] == 0
