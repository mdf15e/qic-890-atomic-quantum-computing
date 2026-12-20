"""Test ideal syndrome cycles for all BB and mitten instances."""

import numpy as np
import pytest

from ion_erasure.circuits.syndrome import css_memory
from ion_erasure.codes import bb, mitten


@pytest.mark.parametrize("name", [*bb.INSTANCES, *mitten.INSTANCES])
def test_noiseless(name: str) -> None:
    """All comparisons and logical Z parities must be deterministic and even."""
    code = bb.bicycle(name) if name in bb.INSTANCES else mitten.mitten(name)
    c = css_memory(code, 3)
    assert c.num_observables == len(code.lz)
    assert c.num_detectors == 4 * len(code.hz) + 2 * len(code.hx)
    assert not np.any(c.compile_detector_sampler(seed=41).sample(40, append_observables=True))
    c.detector_error_model()
