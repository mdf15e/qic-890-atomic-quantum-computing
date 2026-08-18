import numpy as np
import pytest

from src.simulations.physical.physical_depolarizing import (
    BELL_SHOTS,
    DEPOLARIZING_ERROR_PROBABILITY,
    PAULI_SHOTS_PER_BASIS,
    THETA_OVER_PI_VALUES,
    apply_depolarizing_channel,
    estimate_depolarizing_fidelity,
    estimate_independently_depolarized_singlet_probability,
    independently_depolarized_pair_density_matrix,
    main,
    run_depolarizing_fidelity_sweep,
    run_depolarizing_protocol_sweep,
)
from src.simulations.physical.physical_state import (
    physical_resource_density_matrix,
    target_fidelity,
)


def test_depolarizing_channel_matches_the_pauli_mixture() -> None:
    """Match Qulacs depolarization to equal X, Y, and Z error probabilities."""
    rho = physical_resource_density_matrix(theta=0.31, fidelity=1.0, coherence=0.0)
    probability = 0.12
    x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    z = np.diag([1.0, -1.0]).astype(np.complex128)
    expected = (1.0 - probability) * rho + (probability / 3.0) * sum(
        pauli @ rho @ pauli for pauli in (x, y, z)
    )

    actual = apply_depolarizing_channel(rho, probability)

    np.testing.assert_allclose(actual, expected, atol=1.0e-12)


@pytest.mark.parametrize("probability", [-0.01, 1.01])
def test_depolarizing_channel_rejects_invalid_probability(probability: float) -> None:
    """Reject total depolarizing probabilities outside the unit interval."""
    rho = physical_resource_density_matrix(theta=0.2, fidelity=1.0, coherence=0.0)

    with pytest.raises(ValueError, match="0 <= p <= 1"):
        apply_depolarizing_channel(rho, probability)


def test_two_bell_inputs_receive_independent_depolarizing_channels() -> None:
    """Produce the tensor product of two separately depolarized resource states."""
    theta = 0.27
    probability = 0.09
    ideal_rho = physical_resource_density_matrix(theta, fidelity=1.0, coherence=0.0)
    noisy_rho = apply_depolarizing_channel(ideal_rho, probability)

    noisy_pair = independently_depolarized_pair_density_matrix(theta, probability)

    np.testing.assert_allclose(noisy_pair, np.kron(noisy_rho, noisy_rho), atol=1.0e-12)


def test_depolarized_resource_fidelity_matches_closed_form() -> None:
    """Recover F = 1 - 2p/3 for an ideal state under Qulacs depolarization."""
    theta = 0.41
    probability = 0.15
    ideal_rho = physical_resource_density_matrix(theta, fidelity=1.0, coherence=0.0)

    noisy_rho = apply_depolarizing_channel(ideal_rho, probability)

    assert target_fidelity(noisy_rho, theta) == pytest.approx(1.0 - 2.0 * probability / 3.0)


@pytest.mark.parametrize("shots", [0, -1])
def test_depolarized_bell_estimator_rejects_nonpositive_shots(shots: int) -> None:
    """Require a positive sample count for the independently noisy Bell experiment."""
    with pytest.raises(ValueError, match="shots must be positive"):
        estimate_independently_depolarized_singlet_probability(0.2, 0.03, shots, seed=1)


def test_depolarized_bell_estimator_tracks_the_noisy_state_determinant() -> None:
    """Estimate the determinant after independently depolarizing both Bell inputs."""
    theta = 0.29
    probability = 0.075
    ideal_rho = physical_resource_density_matrix(theta, fidelity=1.0, coherence=0.0)
    noisy_rho = apply_depolarizing_channel(ideal_rho, probability)

    estimate = estimate_independently_depolarized_singlet_probability(
        theta,
        probability,
        shots=4_000,
        seed=12345,
    )

    assert estimate.d_hat == pytest.approx(float(np.linalg.det(noisy_rho).real), abs=0.02)


def test_depolarizing_fidelity_estimator_recovers_the_channel_fidelity() -> None:
    """Recover the target-state fidelity produced by the depolarizing channel."""
    probability = 0.075
    estimate = estimate_depolarizing_fidelity(
        theta=0.29,
        error_probability=probability,
        bell_shots=4_000,
        pauli_shots_per_basis=4_000,
        seed=24680,
        bias_correct_coherence=True,
    )

    assert estimate.fidelity_hat == pytest.approx(1.0 - 2.0 * probability / 3.0, abs=0.02)
    assert estimate.copies_used == 20_000


def test_depolarizing_sweep_uses_the_requested_theta_values() -> None:
    """Evaluate every requested angle while preserving the channel's exact infidelity."""
    theta_values = [0.01, 0.025, 0.05]

    result = run_depolarizing_fidelity_sweep(
        theta_values,
        error_probability=0.075,
        bell_shots=500,
        pauli_shots_per_basis=500,
        seed=123,
    )

    np.testing.assert_allclose(result.theta_over_pi, theta_values)
    np.testing.assert_allclose(result.true_infidelities, 0.05, atol=1.0e-12)
    assert np.all(result.infidelity_standard_errors >= 0.0)


def test_depolarizing_protocol_sweep_retains_both_component_estimates() -> None:
    """Retain the Bell estimate and the estimated coherence squared at every angle."""
    result = run_depolarizing_protocol_sweep(
        [0.01, 0.03],
        error_probability=0.075,
        bell_shots=500,
        pauli_shots_per_basis=500,
        seed=456,
    )

    np.testing.assert_allclose(result.bell.exact_values, 0.95 * 0.05, atol=1.0e-12)
    np.testing.assert_allclose(result.coherence.exact_values, 0.0, atol=1.0e-12)
    np.testing.assert_allclose(
        result.bell.estimated_values,
        [estimate.bell.d_hat for estimate in result.estimates],
    )
    np.testing.assert_allclose(
        result.coherence.estimated_values,
        [estimate.coherence.coherence_squared_unbiased for estimate in result.estimates],
    )
    assert np.all(result.bell.standard_errors >= 0.0)
    assert np.all(result.coherence.standard_errors >= 0.0)


def test_depolarizing_sweep_rejects_an_empty_theta_list() -> None:
    """Reject a depolarizing sweep without any theta/pi values."""
    with pytest.raises(ValueError, match="nonempty"):
        run_depolarizing_fidelity_sweep([])


def test_depolarizing_main_reports_and_plots_the_complete_sweep(
    tmp_path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Report both error conventions, print every angle, and save the sweep plot."""
    output_path = tmp_path / "depolarizing-sweep.png"

    main(output_path)

    output = capsys.readouterr().out
    expected_copies = (2 * BELL_SHOTS) + (3 * PAULI_SHOTS_PER_BASIS)
    assert f"depolarizing error probability={DEPOLARIZING_ERROR_PROBABILITY:.6f}" in output
    assert "paper per-Pauli error rate=" in output
    for theta_over_pi in THETA_OVER_PI_VALUES:
        assert f"theta/pi={theta_over_pi:.4f}" in output
    assert f"copies used per theta={expected_copies}" in output
    assert output_path.is_file()
