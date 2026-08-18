import numpy as np
import pytest
from qulacs import QuantumState
from qulacs.gate import DepolarizingNoise, RX

from src.models.surface_code import SurfaceCode
from src.simulations.logical import noisy_d3


DISTANCE = 3


@pytest.fixture(autouse=True)
def small_distance(monkeypatch):
    """Force the module-level distance down so state vectors stay small in tests."""
    monkeypatch.setattr(noisy_d3, "DISTANCE", DISTANCE)


def test_perturbations_at_zero_theta_is_identity() -> None:
    """Verify a zero-angle perturbation leaves the state unchanged."""
    state = QuantumState(DISTANCE**2)
    state.set_Haar_random_state(seed=1)
    expected = state.get_vector()

    noisy_d3.perturbations(state, theta=0.0, p=0.0)

    np.testing.assert_allclose(state.get_vector(), expected)


def test_perturbations_along_logical_path_matches_manual_rx_application(monkeypatch) -> None:
    """Verify logical-path perturbations apply RX only to the first column of data qubits."""
    monkeypatch.setattr(noisy_d3, "PERTURBED_POSITION", "logical_path")
    state = QuantumState(DISTANCE**2)
    state.set_Haar_random_state(seed=2)
    expected = QuantumState(DISTANCE**2)
    expected.load(state.get_vector())  # type: ignore[call-overload]  # qulacs's stub omits the ndarray overload of QuantumState.load
    for q_idx in range(0, DISTANCE**2, DISTANCE):
        RX(q_idx, -2 * 0.1).update_quantum_state(expected)

    noisy_d3.perturbations(state, theta=0.1, p=0.0)

    np.testing.assert_allclose(state.get_vector(), expected.get_vector())


def test_perturbations_on_entire_system_matches_manual_rx_application(monkeypatch) -> None:
    """Verify entire-system perturbations apply RX to every data qubit."""
    monkeypatch.setattr(noisy_d3, "PERTURBED_POSITION", "entire_system")
    state = QuantumState(DISTANCE**2)
    state.set_Haar_random_state(seed=3)
    expected = QuantumState(DISTANCE**2)
    expected.load(state.get_vector())  # type: ignore[call-overload]  # qulacs's stub omits the ndarray overload of QuantumState.load
    for q_idx in range(DISTANCE**2):
        RX(q_idx, -2 * 0.1).update_quantum_state(expected)

    noisy_d3.perturbations(state, theta=0.1, p=0.0)

    np.testing.assert_allclose(state.get_vector(), expected.get_vector())


def test_perturbations_with_noise_keeps_the_state_normalized() -> None:
    """Verify depolarizing noise applied during a perturbation preserves normalization."""
    state = QuantumState(DISTANCE**2)
    state.set_zero_state()

    noisy_d3.perturbations(state, theta=0.2, p=0.05)

    assert np.linalg.norm(state.get_vector()) == pytest.approx(1.0)


def _prepare_noiseless_logical_zero() -> tuple[SurfaceCode, QuantumState, dict, int]:
    """Return a noiselessly prepared logical-zero state for evaluate_logical_error tests."""
    sc = SurfaceCode(d=DISTANCE, noise_model=DepolarizingNoise)
    state = QuantumState(sc.n_qubit())
    state.set_zero_state()
    prep_bp = sc.prepare_logical_zero_by_circuit(state, p=0.0)
    ancilla_idx = DISTANCE**2
    return sc, state, prep_bp, ancilla_idx


def test_evaluate_logical_error_accepts_noiseless_projected_logical_zero() -> None:
    """Verify a noiseless logical-zero sample is accepted with no logical error."""
    sc, state, prep_bp, ancilla_idx = _prepare_noiseless_logical_zero()

    is_valid, is_error = noisy_d3.evaluate_logical_error(
        sc, state, "Projected", 0.0, ancilla_idx, prep_bp
    )

    assert (is_valid, is_error) == (True, False)


def test_evaluate_logical_error_corrects_noiseless_logical_zero_without_error() -> None:
    """Verify the corrected case always accepts samples and reports no error when noiseless."""
    sc, state, prep_bp, ancilla_idx = _prepare_noiseless_logical_zero()

    is_valid, is_error = noisy_d3.evaluate_logical_error(
        sc, state, "Corrected", 0.0, ancilla_idx, prep_bp
    )

    assert (is_valid, is_error) == (True, False)


def test_evaluate_logical_error_rejects_unknown_case_type() -> None:
    """Verify an unrecognized case type is treated as an invalid, error-free sample."""
    sc, state, prep_bp, ancilla_idx = _prepare_noiseless_logical_zero()

    is_valid, is_error = noisy_d3.evaluate_logical_error(
        sc, state, "unknown-case", 0.0, ancilla_idx, prep_bp
    )

    assert (is_valid, is_error) == (False, False)


def test_calculate_pl_is_zero_for_a_noiseless_zero_angle_projected_run() -> None:
    """Verify a noiseless, zero-angle projected run reports zero logical error rate."""
    p_l = noisy_d3.calculate_pL((0.0, DISTANCE, 0.0, 3, "Projected"))

    assert p_l == pytest.approx(0.0)


def test_calculate_pl_falls_back_to_zero_when_no_samples_are_valid() -> None:
    """Verify calculate_pL returns zero rather than dividing by zero valid samples."""
    p_l = noisy_d3.calculate_pL((0.0, DISTANCE, 0.0, 2, "unknown-case"))

    assert p_l == 0.0
