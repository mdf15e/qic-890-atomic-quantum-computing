import numpy as np
import pytest

from src.simulations.logical.logical_coherence import LogicalPauliEstimate
from src.simulations.logical.logical_state_tomography import (
    combine_logical_tomography_estimates,
)
from src.simulations.physical.physical_state_tomography import fidelity_from_pauli_means


def test_combine_logical_tomography_estimates_reconstructs_target_fidelity() -> None:
    """Reconstruct logical target fidelity from projected X/Y/Z sample means."""
    theta = 0.17
    x = LogicalPauliEstimate("X", raw_attempts=20, projection_accepted_count=10, minus_count=2)
    y = LogicalPauliEstimate("Y", raw_attempts=30, projection_accepted_count=10, minus_count=6)
    z = LogicalPauliEstimate("Z", raw_attempts=40, projection_accepted_count=10, minus_count=5)

    estimate = combine_logical_tomography_estimates(x, y, z, theta)

    expected_fidelity = fidelity_from_pauli_means(x.mean, y.mean, z.mean, theta)
    assert estimate.fidelity_hat_raw == pytest.approx(expected_fidelity)
    assert estimate.infidelity_hat == pytest.approx(1.0 - expected_fidelity)
    assert estimate.raw_copies_used == 90
    assert estimate.accepted_copies_used == 30
    assert estimate.infidelity_standard_error > 0.0


def test_combine_logical_tomography_estimates_preserves_linear_density_matrix() -> None:
    """Store the logical Bloch-vector linear inversion without altering its entries."""
    x = LogicalPauliEstimate("X", 20, 10, 3)
    y = LogicalPauliEstimate("Y", 20, 10, 4)
    z = LogicalPauliEstimate("Z", 20, 10, 2)

    estimate = combine_logical_tomography_estimates(x, y, z, theta=0.2)

    expected = 0.5 * np.array(
        [[1.0 + z.mean, x.mean - (1j * y.mean)], [x.mean + (1j * y.mean), 1.0 - z.mean]]
    )
    np.testing.assert_allclose(estimate.density_matrix_hat, expected)


def test_combine_logical_tomography_estimates_rejects_misordered_bases() -> None:
    """Reject Pauli estimates that do not appear in X, Y, Z order."""
    x = LogicalPauliEstimate("X", 10, 5, 1)
    y = LogicalPauliEstimate("Y", 10, 5, 2)

    with pytest.raises(ValueError, match="expected X"):
        combine_logical_tomography_estimates(y, x, y, theta=0.2)
