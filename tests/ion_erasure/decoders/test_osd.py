"""Cross-check packed OSD-0 against a dense binary solve."""

import numpy as np
import pytest

from ion_erasure.circuits.fault_matrix import fault_matrix
from ion_erasure.codes.css import reduce_rows
from ion_erasure.decoders.osd import osd_zero
from ion_erasure.experiment import ideal_memory


@pytest.mark.parametrize(
    ("family", "name"), [("surface", "9_1_3"), ("bb", "72_12_6"), ("mitten", "150_30_10")]
)
def test_dense_solve(family: str, name: str) -> None:
    """Recover the same logical corrections as elimination of the augmented matrix."""
    f = fault_matrix(ideal_memory(family, name, 1))
    rng = np.random.default_rng(333)
    for _ in range(4):
        llr = rng.normal(size=f.checks.shape[1])
        order = np.argsort(llr)
        syn = (f.checks @ rng.integers(2, size=len(llr))) % 2
        a, pivots = reduce_rows(np.column_stack((f.checks.toarray()[:, order], syn)))
        expected = (f.logical.toarray()[:, order[pivots]] @ a[: len(pivots), -1]) % 2
        assert np.array_equal(osd_zero(syn, llr, f.masks, f.logical.shape[0]), expected)


def test_outside_span() -> None:
    """Reject a detector pattern unreachable from the supplied faults."""
    with pytest.raises(ValueError, match="span"):
        osd_zero(np.array([1, 0]), np.zeros(1), [4], 1)
