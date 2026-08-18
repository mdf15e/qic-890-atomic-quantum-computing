from typing import Any

import numpy as np
import pytest

from src.simulations.physical import physical_ver2
from src.simulations.physical.physical_state import physical_resource_density_matrix
from src.simulations.physical.physical_ver2 import (
    estimate_flammia_liu_fidelity,
    estimate_flammia_liu_fidelity_fixed_budget,
    flammia_liu_measurements_per_draw,
    flammia_liu_observable_draws,
    flammia_liu_relevance_distribution,
    main,
    run_flammia_liu_sweep,
    target_pauli_means,
)


def test_target_pauli_means_match_the_rotation_resource_state() -> None:
    """Return the Bloch coordinates of the ideal rotation resource state."""
    theta = 0.17
    means = target_pauli_means(theta)

    assert means == pytest.approx(
        {
            "I": 1.0,
            "X": np.cos(2.0 * theta),
            "Y": -np.sin(2.0 * theta),
            "Z": 0.0,
        }
    )


def test_relevance_distribution_is_normalized_and_never_selects_target_zero_paulis() -> None:
    """Use squared target Pauli coefficients as the relevance probabilities."""
    theta = 0.23
    probabilities = flammia_liu_relevance_distribution(theta)

    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert probabilities["I"] == pytest.approx(0.5)
    assert probabilities["X"] == pytest.approx(0.5 * np.cos(2.0 * theta) ** 2)
    assert probabilities["Y"] == pytest.approx(0.5 * np.sin(2.0 * theta) ** 2)
    assert probabilities["Z"] == 0.0


def test_observable_and_measurement_counts_follow_flammia_liu_formulas() -> None:
    """Match the prescribed numbers of Pauli draws and repeated measurements."""
    additive_error = 0.1
    failure_probability = 0.2
    theta = np.pi / 8.0

    draws = flammia_liu_observable_draws(additive_error, failure_probability)
    measurements = flammia_liu_measurements_per_draw(
        theta,
        additive_error=additive_error,
        failure_probability=failure_probability,
        observable_draws=draws,
    )

    scale = 2.0 * np.log(2.0 / failure_probability) / (draws * additive_error**2)
    assert draws == 500
    assert measurements["I"] == int(np.ceil(scale))
    assert measurements["X"] == int(np.ceil(scale / 0.5))
    assert measurements["Y"] == int(np.ceil(scale / 0.5))
    assert measurements["Z"] == 0


def test_direct_fidelity_estimator_is_exact_for_the_plus_state() -> None:
    """Recover unit fidelity when every selected nonidentity outcome is deterministic."""
    rho = physical_resource_density_matrix(theta=0.0, fidelity=1.0, coherence=0.0)

    estimate = estimate_flammia_liu_fidelity(
        rho,
        theta=0.0,
        additive_error=0.2,
        failure_probability=0.2,
        seed=12345,
    )

    assert estimate.fidelity_hat_raw == pytest.approx(1.0)
    assert estimate.infidelity_hat == pytest.approx(0.0)
    assert estimate.infidelity_standard_error == pytest.approx(0.0)
    assert estimate.copies_used == estimate.physical_copies_by_basis["X"]
    assert estimate.formal_copies_used >= estimate.copies_used


def test_direct_fidelity_estimator_is_reproducible_and_tracks_prepared_fidelity() -> None:
    """Estimate a mixed target-state fidelity reproducibly from relevance-sampled data."""
    theta = 0.15 * np.pi
    rho = physical_resource_density_matrix(theta, fidelity=0.9, coherence=0.02j)
    arguments: dict[str, Any] = {
        "rho": rho,
        "theta": theta,
        "additive_error": 0.05,
        "failure_probability": 0.1,
        "seed": 24680,
    }

    first = estimate_flammia_liu_fidelity(**arguments)
    second = estimate_flammia_liu_fidelity(**arguments)

    assert first == second
    assert first.fidelity_hat_physical == pytest.approx(0.9, abs=0.04)
    assert first.infidelity_standard_error > 0.0
    assert sum(first.draw_counts.values()) == first.observable_draws
    assert first.physical_copies_by_basis["Z"] == 0


def test_fixed_budget_estimator_consumes_exactly_the_requested_copies() -> None:
    """Use every resource copy in a fixed-budget Flammia-Liu estimate."""
    theta = 0.08 * np.pi
    rho = physical_resource_density_matrix(theta, fidelity=0.95, coherence=0.01j)

    estimate = estimate_flammia_liu_fidelity_fixed_budget(
        rho,
        theta,
        physical_copy_budget=137,
        seed=97531,
    )

    assert estimate.copies_used == 137
    assert estimate.formal_copies_used == 137
    assert estimate.observable_draws == 137
    assert sum(estimate.draw_counts.values()) == 137
    assert estimate.copy_budget == 137
    assert estimate.additive_error is None
    assert estimate.failure_probability is None


def test_fixed_budget_estimator_is_exact_for_the_plus_state() -> None:
    """Recover unit fidelity from deterministic fixed-budget X measurements."""
    rho = physical_resource_density_matrix(theta=0.0, fidelity=1.0, coherence=0.0)

    estimate = estimate_flammia_liu_fidelity_fixed_budget(
        rho,
        theta=0.0,
        physical_copy_budget=17,
        seed=19283,
    )

    assert estimate.fidelity_hat_raw == pytest.approx(1.0)
    assert estimate.infidelity_hat == pytest.approx(0.0)
    assert estimate.infidelity_standard_error == pytest.approx(0.0)
    assert estimate.physical_copies_by_basis == {"X": 17, "Y": 0, "Z": 0}


@pytest.mark.parametrize("physical_copy_budget", [0, 1])
def test_fixed_budget_estimator_rejects_insufficient_copy_counts(
    physical_copy_budget: int,
) -> None:
    """Reject a copy budget too small for a sample standard error."""
    rho = physical_resource_density_matrix(theta=0.0, fidelity=1.0, coherence=0.0)

    with pytest.raises(ValueError, match="at least two"):
        estimate_flammia_liu_fidelity_fixed_budget(
            rho,
            theta=0.0,
            physical_copy_budget=physical_copy_budget,
            seed=19283,
        )


def test_flammia_liu_sweep_uses_every_requested_angle() -> None:
    """Return one direct-fidelity estimate and copy count for every requested angle."""
    arguments: dict[str, Any] = {
        "theta_over_pi_values": [0.01, 0.03],
        "resource_infidelity": 0.05,
        "coherence_fraction": 0.2,
        "physical_copy_budget": 101,
        "seed": 13579,
    }

    first = run_flammia_liu_sweep(**arguments)
    second = run_flammia_liu_sweep(**arguments)

    np.testing.assert_allclose(first.fidelity.theta_over_pi, [0.01, 0.03])
    np.testing.assert_allclose(first.fidelity.true_infidelities, 0.05)
    np.testing.assert_allclose(
        first.fidelity.estimated_infidelities,
        second.fidelity.estimated_infidelities,
    )
    assert len(first.estimates) == 2
    assert [estimate.copies_used for estimate in first.estimates] == [101, 101]


def test_flammia_liu_sweep_applies_one_fixed_budget_to_every_angle() -> None:
    """Match every DFE copy count to the fixed comparison budget."""
    result = run_flammia_liu_sweep(
        [0.01, 0.03],
        resource_infidelity=0.05,
        coherence_fraction=0.2,
        physical_copy_budget=73,
        seed=86420,
    )

    assert [estimate.copies_used for estimate in result.estimates] == [73, 73]


def test_flammia_liu_sweep_derives_its_default_budget_from_protocol_shots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Update the default DFE budget whenever either protocol shot count changes."""
    monkeypatch.setattr(physical_ver2, "BELL_SHOTS", 20)
    monkeypatch.setattr(physical_ver2, "PAULI_SHOTS_PER_BASIS", 10)

    result = run_flammia_liu_sweep([0.01, 0.03], seed=64208)

    assert [estimate.copies_used for estimate in result.estimates] == [70, 70]


def test_timestamped_output_directory_matches_the_logical_run_layout(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Create one physical timestamp directory beneath the configured output root."""

    class FixedDatetime:
        """Return a fixed timestamp for output-path verification."""

        @classmethod
        def now(cls):
            """Return an object exposing the required strftime result."""

            class FixedTime:
                """Format one deterministic physical-run timestamp."""

                def strftime(self, pattern: str) -> str:
                    """Verify and return the expected timestamp component."""
                    assert pattern == "%Y%m%d_%H%M%S"
                    return "20260720_123456"

            return FixedTime()

    monkeypatch.setattr(physical_ver2, "datetime", FixedDatetime)

    output_dir = physical_ver2._timestamped_physical_output_dir(tmp_path)

    assert output_dir == tmp_path / "physical_20260720_123456"
    assert output_dir.is_dir()


@pytest.mark.parametrize(
    ("additive_error", "failure_probability"),
    [(0.0, 0.1), (1.0, 0.1), (0.1, 0.0), (0.1, 1.0)],
)
def test_flammia_liu_estimator_rejects_invalid_accuracy_parameters(
    additive_error: float,
    failure_probability: float,
) -> None:
    """Reject error and failure parameters outside their open unit intervals."""
    with pytest.raises(ValueError):
        flammia_liu_observable_draws(additive_error, failure_probability)


def test_main_prints_copy_counts_and_saves_the_dfe_comparison(
    tmp_path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save the Bell, coherence squared, and DFE comparison plots with one log."""
    monkeypatch.setattr(physical_ver2, "THETA_OVER_PI_VALUES", [0.01, 0.03])
    monkeypatch.setattr(physical_ver2, "BELL_SHOTS", 20)
    monkeypatch.setattr(physical_ver2, "PAULI_SHOTS_PER_BASIS", 10)

    returned_output_dir = main(tmp_path)

    output = capsys.readouterr().out
    assert "proposed protocol copies per theta=70" in output
    assert "Flammia-Liu copies per theta=70" in output
    assert output.count("physical copies=70") == 2
    assert returned_output_dir == tmp_path
    assert (tmp_path / physical_ver2.OUTPUT_BELL_FILENAME).is_file()
    assert (tmp_path / physical_ver2.OUTPUT_COHERENCE_FILENAME).is_file()
    assert (tmp_path / physical_ver2.OUTPUT_FILENAME).is_file()
    assert (tmp_path / "physical_ver2_run_log.txt").is_file()
    assert "saved Bell plot=" in output
    assert "saved coherence plot=" in output
    assert "saved fidelity plot=" in output
