from __future__ import annotations

from math import comb

import numpy as np
import pytest

from multi_qubit_squared_distance import (
    estimate_squared_distance,
    pauli_squared_difference_statistic,
    pauli_squared_difference_variance,
)
from multi_qubit_state import (
    prepare_noisy_resource_density_matrix,
    target_state_vector,
)


ANGLE_MULTIPLIERS = [1.0, 1.4, 1.8]


def test_count_formula_matches_the_explicit_degree_two_sum() -> None:
    """Match the count-based statistic to the sum over every distinct shot pair."""
    outcomes = np.array([1.0, -1.0, 1.0, 1.0, -1.0])
    target_mean = 0.23
    centered = outcomes - target_mean
    explicit = sum(
        centered[first] * centered[second]
        for first in range(outcomes.size)
        for second in range(outcomes.size)
        if first != second
    ) / (outcomes.size * (outcomes.size - 1))

    compressed = pauli_squared_difference_statistic(
        int(np.sum(outcomes)),
        shots=outcomes.size,
        target_mean=target_mean,
    )

    assert compressed == pytest.approx(explicit, abs=1.0e-14)


def test_degree_two_statistic_has_the_stated_expectation_and_variance() -> None:
    """Recover the exact first two moments by summing every binomial count."""
    shots = 6
    state_mean = 0.35
    target_mean = -0.2
    plus_probability = 0.5 * (1.0 + state_mean)
    expected_value = 0.0
    expected_square = 0.0
    for plus_count in range(shots + 1):
        probability = (
            comb(shots, plus_count)
            * plus_probability**plus_count
            * (1.0 - plus_probability) ** (shots - plus_count)
        )
        statistic = pauli_squared_difference_statistic(
            2 * plus_count - shots,
            shots=shots,
            target_mean=target_mean,
        )
        expected_value += probability * statistic
        expected_square += probability * statistic**2

    exact_variance = pauli_squared_difference_variance(
        state_mean,
        target_mean,
        shots=shots,
    )

    assert expected_value == pytest.approx((state_mean - target_mean) ** 2)
    assert expected_square - expected_value**2 == pytest.approx(
        exact_variance,
        abs=1.0e-14,
    )


def test_exact_pauli_sum_matches_the_density_matrix_squared_distance() -> None:
    """Match the exact Pauli sum to the squared Hilbert-Schmidt distance."""
    theta = 0.03 * np.pi
    target = target_state_vector(theta, ANGLE_MULTIPLIERS)
    rho = prepare_noisy_resource_density_matrix(
        theta,
        ANGLE_MULTIPLIERS,
        single_qubit_error_rate=0.01,
        cz_error_rate=0.02,
    )
    projector = np.outer(target, target.conj())
    exact_distance = float(np.real(np.trace((rho - projector) @ (rho - projector))))

    estimate = estimate_squared_distance(
        rho,
        target,
        shots_per_pauli=20,
        blocks=1,
        seed=123,
    )

    assert estimate.exact_value == pytest.approx(exact_distance, abs=1.0e-12)


def test_seeded_distance_estimate_is_reproducible_and_counts_every_copy() -> None:
    """Reproduce all blocks and count one copy per nonidentity Pauli measurement."""
    theta = 0.04 * np.pi
    target = target_state_vector(theta, ANGLE_MULTIPLIERS)
    rho = prepare_noisy_resource_density_matrix(
        theta,
        ANGLE_MULTIPLIERS,
        single_qubit_error_rate=0.01,
        cz_error_rate=0.02,
    )

    first = estimate_squared_distance(
        rho,
        target,
        shots_per_pauli=30,
        blocks=3,
        seed=456,
    )
    second = estimate_squared_distance(
        rho,
        target,
        shots_per_pauli=30,
        blocks=3,
        seed=456,
    )

    assert first.h_hat == pytest.approx(second.h_hat, abs=1.0e-15)
    assert first.exact_value == pytest.approx(second.exact_value, abs=1.0e-15)
    assert first.block_values == pytest.approx(second.block_values, abs=1.0e-15)
    assert first.block_standard_errors == pytest.approx(
        second.block_standard_errors,
        abs=1.0e-15,
    )
    assert first.copies_used == 63 * 30 * 3
    assert first.standard_error > 0.0


def test_distance_estimator_rejects_invalid_sampling_parameters() -> None:
    """Reject an undefined degree-two statistic and a nonunique block median."""
    target = target_state_vector(0.1, ANGLE_MULTIPLIERS)
    rho = np.outer(target, target.conj())

    with pytest.raises(ValueError, match="at least two"):
        estimate_squared_distance(
            rho,
            target,
            shots_per_pauli=1,
            blocks=1,
            seed=1,
        )
    with pytest.raises(ValueError, match="positive odd"):
        estimate_squared_distance(
            rho,
            target,
            shots_per_pauli=2,
            blocks=2,
            seed=1,
        )
