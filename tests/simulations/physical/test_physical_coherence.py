import numpy as np
import pytest

from src.simulations.physical.physical_coherence import (
    CoherenceEstimate,
    PauliEstimate,
    _unbiased_squared_pauli_mean,
    build_pauli_measurement_circuit,
    combine_pauli_estimates,
    estimate_coherence_squared,
    estimate_pauli_mean,
    exact_coherence_squared,
    exact_pauli_mean,
    sample_pauli_outcomes,
)
from src.simulations.physical.physical_state import physical_resource_density_matrix


@pytest.mark.parametrize(
    ("basis", "state_vector"),
    [
        ("X", np.array([1.0, 1.0]) / np.sqrt(2.0)),
        ("Y", np.array([1.0, 1.0j]) / np.sqrt(2.0)),
        ("Z", np.array([1.0, 0.0])),
    ],
)
def test_pauli_measurement_circuits_return_plus_one_for_plus_eigenstates(
    basis: str,
    state_vector: np.ndarray,
) -> None:
    """Measure the positive eigenstate of each Pauli operator as plus one."""
    rho = np.outer(state_vector, state_vector.conj())

    build_pauli_measurement_circuit(basis)

    assert exact_pauli_mean(rho, basis) == pytest.approx(1.0, abs=1.0e-12)


def test_pauli_measurement_rejects_unknown_basis() -> None:
    """Reject measurement labels that are not one of the three Pauli bases."""
    with pytest.raises(ValueError, match="basis must be one of"):
        build_pauli_measurement_circuit("A")


def test_pauli_estimate_mean_property() -> None:
    """Convert the observed minus-outcome count into the corresponding Pauli mean."""
    estimate = PauliEstimate(basis="Z", shots=10, minus_count=2)

    assert estimate.mean == pytest.approx(0.6)


@pytest.mark.parametrize("shots", [0, -1])
def test_pauli_estimator_rejects_nonpositive_shots(shots: int) -> None:
    """Require at least one shot when estimating a Pauli expectation value."""
    with pytest.raises(ValueError, match="shots must be positive"):
        estimate_pauli_mean(np.eye(2) / 2.0, "Z", shots=shots, seed=1)


def test_pauli_estimator_normalizes_basis_and_is_reproducible() -> None:
    """Normalize lowercase basis labels without changing seeded measurement results."""
    rho = physical_resource_density_matrix(0.3, 0.9, 0.1j)

    first = estimate_pauli_mean(rho, "x", shots=200, seed=123)
    second = estimate_pauli_mean(rho, "X", shots=200, seed=123)

    assert first == second
    assert first.basis == "X"


def test_pauli_estimator_applies_classical_readout_bit_flips() -> None:
    """Flip every recorded Pauli outcome after the Qulacs measurement sample is drawn."""
    plus_x = np.array([1.0, 1.0]) / np.sqrt(2.0)
    rho = np.outer(plus_x, plus_x.conj())

    estimate = estimate_pauli_mean(rho, "X", shots=20, seed=123, readout_error_rate=1.0)

    assert estimate.minus_count == 20
    assert estimate.mean == pytest.approx(-1.0)


def test_pauli_outcome_sampler_returns_individual_plus_minus_one_results() -> None:
    """Return every Qulacs Pauli sample for use by grouped fidelity estimators."""
    plus_x = np.array([1.0, 1.0]) / np.sqrt(2.0)
    rho = np.outer(plus_x, plus_x.conj())

    outcomes = sample_pauli_outcomes(rho, "X", shots=20, seed=123)

    np.testing.assert_array_equal(outcomes, np.ones(20, dtype=np.int8))


def test_pauli_estimator_rejects_invalid_readout_error_rates() -> None:
    """Reject classical readout-flip probabilities outside the unit interval."""
    with pytest.raises(ValueError, match="readout_error_rate"):
        estimate_pauli_mean(np.eye(2) / 2.0, "Z", shots=10, seed=1, readout_error_rate=1.2)


def test_unbiased_squared_pauli_mean_matches_closed_form() -> None:
    """Match the finite-sample correction for an unbiased squared Pauli mean."""
    estimate = PauliEstimate(basis="Z", shots=10, minus_count=2)

    assert _unbiased_squared_pauli_mean(estimate) == pytest.approx((10 * 0.6**2 - 1) / 9)


def test_unbiased_squared_pauli_mean_requires_two_shots() -> None:
    """Require two independent outcomes to estimate a squared mean without bias."""
    with pytest.raises(ValueError, match="at least two shots"):
        _unbiased_squared_pauli_mean(PauliEstimate("Z", shots=1, minus_count=0))


def test_qulacs_pauli_measurements_reconstruct_coherence_magnitude() -> None:
    """Reconstruct the exact coherence magnitude from the three Pauli expectations."""
    theta = 0.37
    fidelity = 0.91
    coherence = 0.12 + 0.08j
    rho = physical_resource_density_matrix(theta, fidelity, coherence)
    x = exact_pauli_mean(rho, "X")
    y = exact_pauli_mean(rho, "Y")
    z = exact_pauli_mean(rho, "Z")
    a = np.sin(2.0 * theta) * x + np.cos(2.0 * theta) * y

    assert 0.25 * ((z**2) + (a**2)) == pytest.approx(abs(coherence) ** 2)
    assert exact_coherence_squared(rho, theta) == pytest.approx(abs(coherence) ** 2)


def test_coherence_estimate_copies_used_property() -> None:
    """Count every copy measured across the X, Y, and Z sample sets."""
    x = PauliEstimate("X", shots=10, minus_count=2)
    y = PauliEstimate("Y", shots=20, minus_count=3)
    z = PauliEstimate("Z", shots=30, minus_count=4)
    estimate = CoherenceEstimate(x, y, z, 0.0, 0.0, 0.0)

    assert estimate.copies_used == 60


def test_combine_pauli_estimates_rejects_mislabeled_bases() -> None:
    """Reject Pauli statistics supplied in an order inconsistent with their labels."""
    x = PauliEstimate("Y", shots=10, minus_count=2)
    y = PauliEstimate("X", shots=10, minus_count=2)
    z = PauliEstimate("Z", shots=10, minus_count=2)

    with pytest.raises(ValueError, match="expected X"):
        combine_pauli_estimates(x, y, z, theta=0.2)


@pytest.mark.parametrize("shots", [0, 1])
def test_coherence_estimator_requires_two_shots_per_basis(shots: int) -> None:
    """Reject sample sizes that cannot support the unbiased coherence estimator."""
    with pytest.raises(ValueError, match="at least two"):
        estimate_coherence_squared(np.eye(2) / 2.0, 0.2, shots, seed=1)


def test_small_shot_coherence_estimators_track_exact_value() -> None:
    """Keep both coherence estimators close to the prepared value at modest shot count."""
    theta = 0.29
    coherence = 0.10 + 0.12j
    rho = physical_resource_density_matrix(theta, fidelity=0.88, coherence=coherence)
    estimate = estimate_coherence_squared(
        rho,
        theta,
        shots_per_basis=4_000,
        seed=67890,
    )

    assert estimate.coherence_squared_plugin == pytest.approx(abs(coherence) ** 2, abs=0.02)
    assert estimate.coherence_squared_unbiased == pytest.approx(abs(coherence) ** 2, abs=0.02)
