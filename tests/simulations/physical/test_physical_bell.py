import numpy as np
import pytest
from qulacs import QuantumState

from src.simulations.physical.physical_bell import (
    BellEstimate,
    build_bell_measurement_circuit,
    estimate_singlet_probability,
    exact_singlet_probability,
)
from src.simulations.physical.physical_state import physical_resource_density_matrix


def test_bell_estimate_properties() -> None:
    """Derive the singlet frequency and copy count from the recorded Bell outcomes."""
    estimate = BellEstimate(shots=40, singlet_count=7)

    assert estimate.d_hat == pytest.approx(7 / 40)
    assert estimate.copies_used == 80


def test_bell_measurement_circuit_maps_singlet_to_outcome_11() -> None:
    """Map the singlet state to outcome 11, allowing for an irrelevant global phase."""
    singlet = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / np.sqrt(2.0)
    state = QuantumState(2)
    state.load(singlet)

    build_bell_measurement_circuit().update_quantum_state(state)

    expected = np.zeros(4)
    expected[0b11] = 1.0
    np.testing.assert_allclose(np.abs(state.get_vector()) ** 2, expected, atol=1.0e-12)


@pytest.mark.parametrize(
    ("theta", "fidelity", "coherence"),
    [
        (0.0, 0.90, 0.0j),
        (0.31, 0.93, 0.10 + 0.04j),
        (-0.22, 0.80, -0.12j),
    ],
)
def test_qulacs_bell_probability_equals_density_matrix_determinant(
    theta: float,
    fidelity: float,
    coherence: complex,
) -> None:
    """Confirm that the Qulacs singlet probability equals the state's determinant."""
    rho = physical_resource_density_matrix(theta, fidelity, coherence)
    determinant = rho[0, 0] * rho[1, 1] - rho[0, 1] * rho[1, 0]

    assert exact_singlet_probability(rho) == pytest.approx(
        float(np.real(determinant)),
        rel=1.0e-12,
        abs=1.0e-12,
    )


@pytest.mark.parametrize("shots", [0, -1])
def test_bell_estimator_rejects_nonpositive_shots(shots: int) -> None:
    """Require at least one shot when sampling Bell outcomes."""
    with pytest.raises(ValueError, match="shots must be positive"):
        estimate_singlet_probability(np.eye(2) / 2.0, shots=shots, seed=1)


def test_bell_estimator_is_reproducible_for_fixed_seed() -> None:
    """Produce identical Bell counts when the state, shot count, and seed are fixed."""
    rho = physical_resource_density_matrix(0.3, 0.9, 0.1j)

    first = estimate_singlet_probability(rho, shots=200, seed=123)
    second = estimate_singlet_probability(rho, shots=200, seed=123)

    assert first == second


def test_small_shot_bell_estimator_tracks_exact_value() -> None:
    """Keep the sampled singlet frequency close to its exact value at modest shot count."""
    rho = physical_resource_density_matrix(0.29, fidelity=0.88, coherence=0.10 + 0.12j)

    estimate = estimate_singlet_probability(rho, shots=4_000, seed=12345)

    assert estimate.d_hat == pytest.approx(exact_singlet_probability(rho), abs=0.02)
