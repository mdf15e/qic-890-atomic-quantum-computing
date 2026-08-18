from typing import Any

import numpy as np
import pytest

from src.simulations.physical import physical

from src.simulations.physical.physical import (
    THETA_OVER_PI_VALUES,
    PhysicalFidelityEstimate,
    combine_physical_fidelity_estimates,
    estimate_infidelity_standard_error,
    estimate_physical_fidelity,
    main,
    run_physical_fidelity_sweep,
    run_physical_protocol_sweep,
)
from src.simulations.physical.physical_bell import BellEstimate
from src.simulations.physical.physical_coherence import CoherenceEstimate, PauliEstimate


def test_combined_estimator_runs_with_small_shot_budget() -> None:
    """Recover the prepared fidelity within sampling error using a modest copy budget."""
    estimate = estimate_physical_fidelity(
        theta=0.17 * np.pi,
        fidelity=0.95,
        coherence=0.60 * np.sqrt(0.95 * 0.05) * np.exp(0.35j * np.pi),
        bell_shots=2_000,
        pauli_shots_per_basis=2_000,
        seed=24680,
        bias_correct_coherence=True,
    )

    assert estimate.infidelity_hat == pytest.approx(0.05, abs=0.02)
    assert estimate.fidelity_hat == pytest.approx(0.95, abs=0.02)
    assert estimate.copies_used == 10_000
    assert not estimate.physical_projection_applied


def test_physical_fidelity_estimate_properties() -> None:
    """Combine component copy counts and report when the physical bound clips the result."""
    bell = BellEstimate(shots=10, singlet_count=1)
    pauli = PauliEstimate("X", shots=10, minus_count=5)
    coherence = CoherenceEstimate(pauli, pauli, pauli, 0.0, 0.0, 0.0)
    estimate = PhysicalFidelityEstimate(
        bell=bell,
        coherence=coherence,
        s_hat_raw=0.3,
        s_hat_physical=0.25,
        fidelity_hat=0.5,
        infidelity_hat=0.5,
        used_bias_correction=False,
    )

    assert estimate.copies_used == 50
    assert estimate.physical_projection_applied


def test_combined_estimator_selects_requested_coherence_estimator() -> None:
    """Use the requested plug-in or bias-corrected coherence term in the final estimate."""
    arguments: dict[str, Any] = {
        "theta": 0.3,
        "fidelity": 0.9,
        "coherence": 0.1j,
        "bell_shots": 200,
        "pauli_shots_per_basis": 200,
        "seed": 123,
    }

    plugin = estimate_physical_fidelity(**arguments, bias_correct_coherence=False)
    unbiased = estimate_physical_fidelity(**arguments, bias_correct_coherence=True)

    assert plugin.s_hat_raw == pytest.approx(
        plugin.bell.d_hat + plugin.coherence.coherence_squared_plugin
    )
    assert unbiased.s_hat_raw == pytest.approx(
        unbiased.bell.d_hat + unbiased.coherence.coherence_squared_unbiased
    )
    assert not plugin.used_bias_correction
    assert unbiased.used_bias_correction


def test_component_combiner_uses_the_requested_coherence_correction() -> None:
    """Combine fixed component estimates with the selected coherence correction."""
    bell = BellEstimate(shots=100, singlet_count=10)
    pauli = PauliEstimate("X", shots=10, minus_count=5)
    coherence = CoherenceEstimate(
        pauli,
        pauli,
        pauli,
        a_hat=0.0,
        coherence_squared_plugin=0.02,
        coherence_squared_unbiased=0.01,
    )

    plugin = combine_physical_fidelity_estimates(
        bell,
        coherence,
        bias_correct_coherence=False,
    )
    unbiased = combine_physical_fidelity_estimates(
        bell,
        coherence,
        bias_correct_coherence=True,
    )

    assert plugin.s_hat_raw == pytest.approx(0.12)
    assert unbiased.s_hat_raw == pytest.approx(0.11)


def test_infidelity_standard_error_propagates_bell_binomial_variance() -> None:
    """Propagate a Bell-only binomial uncertainty through the infidelity inversion."""
    bell = BellEstimate(shots=100, singlet_count=10)
    pauli = PauliEstimate("X", shots=10, minus_count=5)
    coherence = CoherenceEstimate(pauli, pauli, pauli, 0.0, 0.0, 0.0)
    estimate = combine_physical_fidelity_estimates(
        bell,
        coherence,
        bias_correct_coherence=False,
    )

    standard_error = estimate_infidelity_standard_error(estimate, theta=0.0)

    expected = np.sqrt(0.1 * 0.9 / 100) / np.sqrt(1.0 - 4.0 * 0.1)
    assert standard_error == pytest.approx(expected)


def test_combined_estimator_rejects_low_fidelity_branch() -> None:
    """Reject states outside the high-fidelity branch used to invert the estimator."""
    with pytest.raises(ValueError, match="fidelity >= 1/2"):
        estimate_physical_fidelity(
            theta=0.2,
            fidelity=0.49,
            coherence=0.0,
            bell_shots=10,
            pauli_shots_per_basis=10,
        )


def test_general_fidelity_sweep_uses_the_requested_theta_values() -> None:
    """Evaluate every requested theta/pi value with reproducible independent samples."""
    theta_values = [0.01, 0.03]
    first = run_physical_fidelity_sweep(
        theta_values,
        resource_infidelity=0.05,
        coherence_fraction=0.2,
        bell_shots=500,
        pauli_shots_per_basis=500,
        seed=123,
    )
    second = run_physical_fidelity_sweep(
        theta_values,
        resource_infidelity=0.05,
        coherence_fraction=0.2,
        bell_shots=500,
        pauli_shots_per_basis=500,
        seed=123,
    )

    np.testing.assert_allclose(first.theta_over_pi, theta_values)
    np.testing.assert_allclose(first.true_infidelities, 0.05)
    np.testing.assert_allclose(first.estimated_infidelities, second.estimated_infidelities)
    np.testing.assert_allclose(
        first.infidelity_standard_errors,
        second.infidelity_standard_errors,
    )
    assert np.all(first.infidelity_standard_errors >= 0.0)


def test_protocol_sweep_retains_bell_and_coherence_squared_estimates() -> None:
    """Retain the sampled Bell and coherence squared values used by the final estimate."""
    fidelity = 0.95
    coherence_fraction = 0.2
    expected_coherence_squared = coherence_fraction**2 * fidelity * (1.0 - fidelity)
    result = run_physical_protocol_sweep(
        [0.01, 0.03],
        resource_infidelity=1.0 - fidelity,
        coherence_fraction=coherence_fraction,
        bell_shots=500,
        pauli_shots_per_basis=500,
        seed=321,
    )

    np.testing.assert_allclose(result.fidelity.theta_over_pi, [0.01, 0.03])
    np.testing.assert_allclose(result.bell.theta_over_pi, [0.01, 0.03])
    np.testing.assert_allclose(result.coherence.theta_over_pi, [0.01, 0.03])
    np.testing.assert_allclose(
        result.coherence.exact_values,
        expected_coherence_squared,
        atol=1.0e-12,
    )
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


def test_general_fidelity_sweep_rejects_an_empty_theta_list() -> None:
    """Reject a sweep that does not contain any theta/pi values."""
    with pytest.raises(ValueError, match="nonempty"):
        run_physical_fidelity_sweep([])


def test_main_prints_and_plots_complete_sweep_summary(
    tmp_path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Print both copy budgets and save the physical comparison plot."""
    output_path = tmp_path / "general-sweep.png"
    monkeypatch.setattr(physical, "BELL_SHOTS", 200)
    monkeypatch.setattr(physical, "PAULI_SHOTS_PER_BASIS", 100)

    main(output_path)

    output = capsys.readouterr().out
    for theta_over_pi in THETA_OVER_PI_VALUES:
        assert f"theta/pi={theta_over_pi:.4f}" in output
    expected_copies = (2 * 200) + (3 * 100)
    assert f"copies used per theta={expected_copies}" in output
    assert f"state tomography copies per theta={expected_copies}" in output
    assert output_path.is_file()
