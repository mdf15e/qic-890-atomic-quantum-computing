from __future__ import annotations

import numpy as np
import pytest

from multi_qubit_flammia_liu import (
    estimate_flammia_liu_fidelity_fixed_budget,
    nonidentity_relevance_distribution,
    target_pauli_means,
)
from multi_qubit_pauli import pauli_expectation_values
from multi_qubit_state import (
    exact_protocol_quantities,
    prepare_noisy_resource_density_matrix,
    target_state_vector,
)


ANGLE_MULTIPLIERS = [1.0, 1.4, 1.8]


def test_nonidentity_relevance_probabilities_are_normalized() -> None:
    """Normalize the pure target's nonidentity Pauli relevance weights to one."""
    target = target_state_vector(0.03 * np.pi, ANGLE_MULTIPLIERS)

    indices, probabilities = nonidentity_relevance_distribution(target)

    assert indices.size > 0
    assert np.sum(probabilities) == pytest.approx(1.0, abs=1.0e-12)
    assert np.all(probabilities > 0.0)


def test_fixed_budget_dfe_consumes_exactly_the_requested_number_of_states() -> None:
    """Keep the Flammia-Liu resource-state count equal to the proposed protocol budget."""
    theta = 0.03 * np.pi
    target = target_state_vector(theta, ANGLE_MULTIPLIERS)
    rho = prepare_noisy_resource_density_matrix(
        theta,
        ANGLE_MULTIPLIERS,
        single_qubit_error_rate=0.001,
        cz_error_rate=0.005,
    )

    estimate = estimate_flammia_liu_fidelity_fixed_budget(
        rho,
        target,
        physical_copy_budget=12_345,
        seed=123,
    )

    assert estimate.copies_used == 12_345
    assert estimate.copy_budget == 12_345


def test_conditioned_relevance_estimator_has_the_exact_fidelity_expectation() -> None:
    """Recover the target fidelity from the conditional nonidentity relevance distribution."""
    theta = 0.02 * np.pi
    target = target_state_vector(theta, ANGLE_MULTIPLIERS)
    rho = prepare_noisy_resource_density_matrix(
        theta,
        ANGLE_MULTIPLIERS,
        single_qubit_error_rate=0.001,
        cz_error_rate=0.005,
    )
    exact = exact_protocol_quantities(rho, target)
    target_means = target_pauli_means(target)
    state_means = pauli_expectation_values(rho)
    indices, probabilities = nonidentity_relevance_distribution(target)

    expected_fidelity = 1.0 / 8.0 + (7.0 / 8.0) * np.sum(
        probabilities * state_means[indices] / target_means[indices]
    )

    assert expected_fidelity == pytest.approx(exact.fidelity, abs=1.0e-12)


def test_seeded_dfe_estimate_tracks_the_exact_three_qubit_fidelity() -> None:
    """Recover the noisy three-qubit target fidelity with relevance-sampled Pauli outcomes."""
    theta = 0.04 * np.pi
    target = target_state_vector(theta, ANGLE_MULTIPLIERS)
    rho = prepare_noisy_resource_density_matrix(
        theta,
        ANGLE_MULTIPLIERS,
        single_qubit_error_rate=0.001,
        cz_error_rate=0.005,
    )
    exact = exact_protocol_quantities(rho, target)

    estimate = estimate_flammia_liu_fidelity_fixed_budget(
        rho,
        target,
        physical_copy_budget=200_000,
        seed=456,
    )

    assert estimate.infidelity_hat == pytest.approx(exact.infidelity, abs=0.01)
    assert estimate.infidelity_standard_error > 0.0
