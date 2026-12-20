"""Check block, bit and ambiguity statistics on small ensembles."""

import numpy as np
import pytest

from ion_erasure.analysis.statistics import bound_stats, failure_stats


def test_correlated_bits() -> None:
    """Count several errors on a single shot as one block failure."""
    stats = failure_stats(np.array([[1, 0], [1, 1], [0, 0], [0, 0]], bool))
    assert stats["block"] == 0.5
    assert stats["marginal"] == 0.375
    assert stats["marginal_se"] == pytest.approx(np.std([0.5, 1, 0, 0], ddof=1) / 2)
    assert stats["error_histogram"] == "2 1 1"
    assert stats["bit_failures"] == "2 1"
    assert stats["low95"] < 0.5 < stats["high95"]


def test_limits_and_rank() -> None:
    """Preserve uncertainty at zero failures and average the nonlinear rank bound."""
    stats = failure_stats(np.zeros((1000, 1), bool))
    assert stats["low95"] == 0
    assert stats["high95"] == pytest.approx(1 - 0.025**0.001)
    assert bound_stats(np.array([0, 1, 2]), 2)["bound"] == pytest.approx(1.25 / 3)
