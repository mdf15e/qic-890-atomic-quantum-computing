from typing import Any

import numpy as np
import pytest

from src.simulations.physical.physical_state import physical_resource_density_matrix
from src.simulations.physical.physical_state_tomography import (
    allocate_tomography_shots,
    density_matrix_from_pauli_means,
    estimate_state_tomography,
    fidelity_from_pauli_means,
    run_state_tomography_sweep,
    tomography_infidelity_standard_error,
)


@pytest.mark.parametrize(
    ("total_copies", "expected"),
    [
        (3, {"X": 1, "Y": 1, "Z": 1}),
        (4, {"X": 2, "Y": 1, "Z": 1}),
        (5, {"X": 2, "Y": 2, "Z": 1}),
        (6, {"X": 2, "Y": 2, "Z": 2}),
        (2_000_000, {"X": 666_667, "Y": 666_667, "Z": 666_666}),
    ],
)
def test_allocate_tomography_shots_preserves_any_total_copy_budget(
    total_copies: int,
    expected: dict[str, int],
) -> None:
    """Distribute every copy across the three Pauli bases without special-case totals."""
    allocation = allocate_tomography_shots(total_copies)

    assert allocation == expected
    assert sum(allocation.values()) == total_copies


def test_density_matrix_from_pauli_means_reconstructs_the_bloch_state() -> None:
    """Reconstruct the expected Hermitian trace-one matrix from Bloch coordinates."""
    density_matrix = density_matrix_from_pauli_means(0.4, -0.2, 0.6)
    expected = np.array([[0.8, 0.2 + 0.1j], [0.2 - 0.1j, 0.2]], dtype=np.complex128)

    np.testing.assert_allclose(density_matrix, expected)
    assert np.trace(density_matrix) == pytest.approx(1.0)


def test_fidelity_from_pauli_means_matches_the_prepared_target_fidelity() -> None:
    """Recover target fidelity directly from exact tomographic Pauli means."""
    theta = 0.23
    fidelity = 0.93
    coherence = 0.04 + 0.02j
    rho = physical_resource_density_matrix(theta, fidelity, coherence)
    x_mean = float(2.0 * rho[0, 1].real)
    y_mean = float(-2.0 * rho[0, 1].imag)
    z_mean = float((rho[0, 0] - rho[1, 1]).real)

    assert fidelity_from_pauli_means(x_mean, y_mean, z_mean, theta) == pytest.approx(fidelity)


def test_state_tomography_uses_three_independent_pauli_sample_sets() -> None:
    """Estimate fidelity with Qulacs X/Y/Z samples and count all measured copies."""
    theta = 0.19
    rho = physical_resource_density_matrix(theta, fidelity=0.9, coherence=0.03j)

    estimate = estimate_state_tomography(
        rho,
        theta,
        shots_by_basis={"X": 4_001, "Y": 4_000, "Z": 3_999},
        seed=12345,
    )

    assert estimate.fidelity_hat_physical == pytest.approx(0.9, abs=0.02)
    assert estimate.copies_used == 12_000
    assert estimate.infidelity_standard_error > 0.0


def test_tomography_standard_error_matches_independent_pauli_variances() -> None:
    """Propagate the exact X/Y Bernoulli variances through target fidelity."""
    theta = 0.31
    x_mean = 0.4
    y_mean = -0.2
    shots = 2_000
    expected_variance = 0.25 * (
        (np.cos(2.0 * theta) ** 2) * (1.0 - x_mean**2) / shots
        + (np.sin(2.0 * theta) ** 2) * (1.0 - y_mean**2) / shots
    )

    standard_error = tomography_infidelity_standard_error(
        x_mean,
        y_mean,
        theta,
        shots,
        shots,
    )

    assert standard_error == pytest.approx(np.sqrt(expected_variance))


def test_state_tomography_sweep_is_reproducible_and_preserves_true_infidelity() -> None:
    """Run all requested angles with reproducible samples and a fixed true infidelity."""
    arguments: dict[str, Any] = {
        "theta_over_pi_values": [0.01, 0.03],
        "resource_infidelity": 0.05,
        "coherence_fraction": 0.2,
        "coherence_phase": 0.35 * np.pi,
        "total_copies": 3_001,
        "seed": 24680,
    }

    first = run_state_tomography_sweep(**arguments)
    second = run_state_tomography_sweep(**arguments)

    np.testing.assert_allclose(first.true_infidelities, 0.05)
    np.testing.assert_allclose(first.estimated_infidelities, second.estimated_infidelities)
    np.testing.assert_allclose(
        first.infidelity_standard_errors,
        second.infidelity_standard_errors,
    )


@pytest.mark.parametrize("total_copies", [0, 2, -1])
def test_state_tomography_rejects_too_few_total_copies(total_copies: int) -> None:
    """Reject tomography budgets that cannot measure all three Pauli bases."""
    with pytest.raises(ValueError, match="at least three"):
        run_state_tomography_sweep(
            [0.01],
            resource_infidelity=0.1,
            coherence_fraction=0.0,
            coherence_phase=0.0,
            total_copies=total_copies,
            seed=1,
        )
