"""Validate CSS consistency and gate incidence checks."""

from dataclasses import replace

import numpy as np
import pytest

from ion_erasure.codes.bb import bicycle
from ion_erasure.codes.css import reduce_rows


def test_binary_rank() -> None:
    """A binary dependence need not be a real linear dependence."""
    _, pivots = reduce_rows(np.array([[1, 1, 0], [0, 1, 1], [1, 0, 1]]))
    assert pivots == [0, 1]


def test_invalid_css() -> None:
    """Reject broken logical bases, lost interactions and collisions."""
    code = bicycle("72_12_6")
    with pytest.raises(ValueError, match="conjugate"):
        replace(code, lx=np.zeros_like(code.lx))
    with pytest.raises(ValueError, match="incidence"):
        replace(code, layers=code.layers[1:])
    with pytest.raises(ValueError, match="overlapping"):
        replace(code, layers=[code.layers[0] * 2] + code.layers[1:])
