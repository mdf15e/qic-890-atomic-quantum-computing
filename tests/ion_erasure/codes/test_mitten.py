"""Check the published schedules against the code matrices."""

import numpy as np
import pytest

from ion_erasure.codes.mitten import INSTANCES, mitten


@pytest.mark.parametrize("name", INSTANCES)
def test_degrees(name: str) -> None:
    """Verify the exposure of each of the five data blocks."""
    code = mitten(name)
    k = len(code.lz)
    assert len(code.layers) == 24
    assert np.all(code.hx.sum(axis=1) == 9) and np.all(code.hz.sum(axis=1) == 9)
    assert np.array_equal(code.hx.sum(0) + code.hz.sum(0), np.repeat([6, 6, 6, 6, 12], k))


def test_bad_name() -> None:
    """Do not interpret arbitrary input as a path."""
    with pytest.raises(ValueError):
        mitten("bad")
