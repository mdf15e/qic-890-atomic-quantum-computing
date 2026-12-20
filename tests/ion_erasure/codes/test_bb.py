"""Verify the two bivariate bicycle constructions."""

import numpy as np
import pytest

from ion_erasure.codes.bb import INSTANCES, bicycle


@pytest.mark.parametrize("name", INSTANCES)
def test_bicycle(name: str) -> None:
    """Check both row and column weights and the published layer depths."""
    code = bicycle(name)
    n = int(name.split("_")[0])
    assert code.lz.shape == (12, n)
    assert len(code.layers) == 7
    assert [len(layer) for layer in code.layers] == [n // 2] + [n] * 5 + [n // 2]
    assert all(np.all(h.sum(1) == 6) and np.all(h.sum(0) == 3) for h in (code.hx, code.hz))
    assert list(np.flatnonzero(code.hx[0])) == [1, 2, 18, n // 2 + 3, n // 2 + 6, n // 2 + 12]
