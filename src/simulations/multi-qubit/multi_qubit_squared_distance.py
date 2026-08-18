from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from multi_qubit_pauli import pauli_expectation_values
from multi_qubit_state import HILBERT_DIMENSION, validate_density_matrix


@dataclass(frozen=True)
class SquaredDistanceEstimate:
    """Blockwise estimate of the squared distance between the state and target."""

    h_hat: float
    exact_value: float
    block_values: tuple[float, ...]
    block_standard_errors: tuple[float, ...]
    shots_per_pauli: int
    blocks: int
    copies_used: int
    standard_error: float


def _validate_target_state(target_state: np.ndarray) -> np.ndarray:
    """Validate and copy a normalized three-qubit target vector."""
    target = np.asarray(target_state, dtype=np.complex128)
    if target.shape != (HILBERT_DIMENSION,):
        raise ValueError(f"target_state must have shape ({HILBERT_DIMENSION},).")
    if not np.isclose(np.vdot(target, target), 1.0, atol=1.0e-11):
        raise ValueError("target_state must be normalized.")
    return np.array(target, copy=True)


def pauli_squared_difference_statistic(
    outcome_sum: int | np.integer,
    *,
    shots: int,
    target_mean: float,
) -> float:
    """Evaluate the degree-two statistic from the sum of Pauli outcomes."""
    if shots < 2:
        raise ValueError("shots must be at least two.")
    measured_sum = int(outcome_sum)
    if abs(measured_sum) > shots or (measured_sum + shots) % 2 != 0:
        raise ValueError("outcome_sum is incompatible with the requested shot count.")
    target_expectation = float(target_mean)
    if not -1.0 <= target_expectation <= 1.0:
        raise ValueError("target_mean must lie in [-1, 1].")

    centered_sum = measured_sum - shots * target_expectation
    centered_square_sum = (
        shots * (1.0 + target_expectation**2) - 2.0 * target_expectation * measured_sum
    )
    return float((centered_sum**2 - centered_square_sum) / (shots * (shots - 1)))


def pauli_squared_difference_variance(
    state_mean: float,
    target_mean: float,
    *,
    shots: int,
) -> float:
    """Return the exact variance of one degree-two Pauli statistic."""
    if shots < 2:
        raise ValueError("shots must be at least two.")
    measured_expectation = float(state_mean)
    target_expectation = float(target_mean)
    if not -1.0 <= measured_expectation <= 1.0:
        raise ValueError("state_mean must lie in [-1, 1].")
    if not -1.0 <= target_expectation <= 1.0:
        raise ValueError("target_mean must lie in [-1, 1].")

    difference = measured_expectation - target_expectation
    outcome_variance = 1.0 - measured_expectation**2
    return float(
        4.0 * difference**2 * outcome_variance / shots
        + 2.0 * outcome_variance**2 / (shots * (shots - 1))
    )


def estimate_squared_distance(
    rho: np.ndarray,
    target_state: np.ndarray,
    *,
    shots_per_pauli: int,
    blocks: int,
    seed: int,
) -> SquaredDistanceEstimate:
    """Estimate tr[(rho-P)^2] from every nonidentity Pauli string."""
    matrix = validate_density_matrix(rho)
    target = _validate_target_state(target_state)
    if shots_per_pauli < 2:
        raise ValueError("shots_per_pauli must be at least two.")
    if blocks <= 0 or blocks % 2 == 0:
        raise ValueError("blocks must be a positive odd integer.")

    projector = np.outer(target, target.conj())
    state_means = pauli_expectation_values(matrix)
    target_means = pauli_expectation_values(projector)
    differences = state_means - target_means
    exact_value = float(np.sum(differences[1:] ** 2) / HILBERT_DIMENSION)

    rng = np.random.default_rng(seed)
    block_values: list[float] = []
    block_standard_errors: list[float] = []
    nonidentity_state_means = state_means[1:]
    nonidentity_target_means = target_means[1:]
    plus_probabilities = 0.5 * (1.0 + nonidentity_state_means)
    for _ in range(blocks):
        plus_counts = rng.binomial(shots_per_pauli, plus_probabilities)
        outcome_sums = 2 * plus_counts - shots_per_pauli
        statistics = np.array(
            [
                pauli_squared_difference_statistic(
                    outcome_sum,
                    shots=shots_per_pauli,
                    target_mean=target_mean,
                )
                for outcome_sum, target_mean in zip(
                    outcome_sums,
                    nonidentity_target_means,
                    strict=True,
                )
            ],
            dtype=float,
        )
        block_values.append(float(np.sum(statistics) / HILBERT_DIMENSION))

        sampled_means = np.clip(
            outcome_sums / shots_per_pauli,
            -1.0,
            1.0,
        )
        estimated_variances = np.array(
            [
                pauli_squared_difference_variance(
                    state_mean,
                    target_mean,
                    shots=shots_per_pauli,
                )
                for state_mean, target_mean in zip(
                    sampled_means,
                    nonidentity_target_means,
                    strict=True,
                )
            ],
            dtype=float,
        )
        block_standard_errors.append(
            float(np.sqrt(np.sum(estimated_variances)) / HILBERT_DIMENSION)
        )

    values = tuple(block_values)
    errors = tuple(block_standard_errors)
    if blocks == 1:
        standard_error = errors[0]
    else:
        standard_error = float(
            np.sqrt(np.pi / (2.0 * blocks)) * np.sqrt(np.mean(np.square(errors)))
        )
    copies_used = (HILBERT_DIMENSION**2 - 1) * shots_per_pauli * blocks
    return SquaredDistanceEstimate(
        h_hat=float(np.median(values)),
        exact_value=exact_value,
        block_values=values,
        block_standard_errors=errors,
        shots_per_pauli=shots_per_pauli,
        blocks=blocks,
        copies_used=copies_used,
        standard_error=standard_error,
    )
