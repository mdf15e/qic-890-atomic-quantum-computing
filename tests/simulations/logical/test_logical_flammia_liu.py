import numpy as np
import pytest

from src.simulations.logical import logical_flammia_liu
from src.simulations.logical.logical_coherence import LogicalPauliEstimate
from src.simulations.logical.logical_flammia_liu import (
    allocate_flammia_liu_raw_attempts,
    comparison_raw_copy_budget,
    estimate_logical_flammia_liu_fidelity,
    logical_flammia_liu_relevance_distribution,
    resolve_flammia_liu_raw_copy_budget,
)


def test_logical_relevance_distribution_uses_the_target_x_and_y_coefficients() -> None:
    """Allocate DFE observables from the squared ideal logical Pauli means."""
    theta = 0.17

    relevance = logical_flammia_liu_relevance_distribution(theta)

    assert relevance == pytest.approx(
        {
            "X": np.cos(2.0 * theta) ** 2,
            "Y": np.sin(2.0 * theta) ** 2,
            "Z": 0.0,
        }
    )
    assert sum(relevance.values()) == pytest.approx(1.0)


def test_logical_dfe_allocation_uses_every_raw_copy_reproducibly() -> None:
    """Preserve the fixed raw-copy budget under seeded relevance sampling."""
    first = allocate_flammia_liu_raw_attempts(0.11, 137, seed=24680)
    second = allocate_flammia_liu_raw_attempts(0.11, 137, seed=24680)

    assert first == second
    assert sum(first.values()) == 137
    assert first["Z"] == 0


def test_logical_dfe_estimator_reuses_the_rust_pauli_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forward projection, operation noise, backend, and seed to the logical Pauli kernel."""
    calls = []

    def fake_estimate_logical_pauli_basis(**kwargs) -> LogicalPauliEstimate:
        """Return deterministic plus outcomes while recording kernel arguments."""
        calls.append(kwargs)
        return LogicalPauliEstimate(
            basis=kwargs["basis"],
            raw_attempts=kwargs["raw_attempts"],
            projection_accepted_count=kwargs["raw_attempts"],
            minus_count=0,
        )

    monkeypatch.setattr(
        logical_flammia_liu.logical,
        "estimate_logical_pauli_basis",
        fake_estimate_logical_pauli_basis,
    )

    estimate = estimate_logical_flammia_liu_fidelity(
        theta=0.0,
        resource_error_rate=0.005,
        total_raw_copies=17,
        operation_error_rate=0.007,
        projection_error_rate=0.011,
        backend="rust",
        seed=13579,
    )

    assert len(calls) == 1
    assert calls[0]["basis"] == "X"
    assert calls[0]["raw_attempts"] == 17
    assert calls[0]["operation_error_rate"] == pytest.approx(0.007)
    assert calls[0]["projection_error_rate"] == pytest.approx(0.011)
    assert calls[0]["backend"] == "rust"
    assert estimate.raw_copies_used == 17
    assert estimate.accepted_copies_used == 17
    assert estimate.fidelity_hat_raw == pytest.approx(1.0)
    assert estimate.infidelity_hat == pytest.approx(0.0)
    assert estimate.infidelity_standard_error == pytest.approx(0.0)


def test_logical_dfe_estimator_uses_only_projection_accepted_outcomes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Normalize the DFE average and its standard error by accepted logical states."""

    def fake_estimate_logical_pauli_basis(**kwargs) -> LogicalPauliEstimate:
        """Reject half the attempts and return a basis-dependent logical mean."""
        accepted = max(2, kwargs["raw_attempts"] // 2)
        minus_count = accepted // 4 if kwargs["basis"] == "X" else (3 * accepted) // 4
        return LogicalPauliEstimate(
            basis=kwargs["basis"],
            raw_attempts=kwargs["raw_attempts"],
            projection_accepted_count=accepted,
            minus_count=minus_count,
        )

    monkeypatch.setattr(
        logical_flammia_liu.logical,
        "estimate_logical_pauli_basis",
        fake_estimate_logical_pauli_basis,
    )
    theta = np.pi / 8.0

    estimate = estimate_logical_flammia_liu_fidelity(
        theta=theta,
        resource_error_rate=0.005,
        total_raw_copies=200,
        operation_error_rate=0.0,
        backend="rust",
        seed=97531,
    )

    target_means = {
        "X": np.cos(2.0 * theta),
        "Y": -np.sin(2.0 * theta),
    }
    contribution_sum = 0.0
    contribution_squared_sum = 0.0
    for basis, target_mean in target_means.items():
        accepted = estimate.accepted_copies_by_basis[basis]
        outcome_sum = accepted - (2 * estimate.minus_counts_by_basis[basis])
        contribution_sum += outcome_sum / (2.0 * target_mean)
        contribution_squared_sum += accepted / (4.0 * target_mean**2)
    accepted_total = estimate.accepted_copies_used
    expected_fidelity = 0.5 + (contribution_sum / accepted_total)
    centered_sum_squares = contribution_squared_sum - ((contribution_sum**2) / accepted_total)
    expected_standard_error = np.sqrt(
        centered_sum_squares / ((accepted_total - 1) * accepted_total)
    )

    assert estimate.raw_copies_used == 200
    assert estimate.accepted_copies_used < estimate.raw_copies_used
    assert estimate.fidelity_hat_raw == pytest.approx(expected_fidelity)
    assert estimate.infidelity_standard_error == pytest.approx(expected_standard_error)


def test_comparison_budget_counts_two_copies_for_each_bell_attempt() -> None:
    """Count both resource states consumed by every proposed-protocol Bell attempt."""
    assert comparison_raw_copy_budget(20, 10) == 70


def test_budget_resolver_matches_the_protocol_unless_explicitly_overridden() -> None:
    """Share the automatic and explicit DFE budget rules across comparison programs."""
    assert resolve_flammia_liu_raw_copy_budget(20, 10, None) == 70
    assert resolve_flammia_liu_raw_copy_budget(20, 10, 101) == 101

    with pytest.raises(TypeError, match="integer"):
        resolve_flammia_liu_raw_copy_budget(20, 10, 100.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="at least two"):
        resolve_flammia_liu_raw_copy_budget(20, 10, 1)
