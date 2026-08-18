from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from multi_qubit_pauli import (
    build_observable_families,
    estimate_quadratic_pauli_sum,
    pauli_expectation_values,
)
from multi_qubit_state import HILBERT_DIMENSION, validate_density_matrix


@dataclass(frozen=True)
class TrASquaredEstimate:
    """Estimate of the purity of the density-matrix block orthogonal to the target."""

    tr_a_squared_hat: float
    exact_value: float
    block_values: tuple[float, ...]
    shots_per_observable: int
    blocks: int
    copies_used: int
    standard_error: float


def estimate_tr_a_squared(
    rho: np.ndarray,
    target_state: np.ndarray,
    *,
    shots_per_observable: int,
    blocks: int,
    seed: int,
) -> TrASquaredEstimate:
    """Estimate tr[(Q rho Q)^2] with independent Pauli-sampling batches."""
    matrix = validate_density_matrix(rho)
    pauli_means = pauli_expectation_values(matrix)
    families = build_observable_families(target_state)
    quadratic = estimate_quadratic_pauli_sum(
        families.tr_a_coefficients,
        pauli_means,
        normalization=HILBERT_DIMENSION,
        shots_per_observable=shots_per_observable,
        blocks=blocks,
        seed=seed,
    )
    return TrASquaredEstimate(
        tr_a_squared_hat=quadratic.value,
        exact_value=quadratic.exact_value,
        block_values=quadratic.block_values,
        shots_per_observable=shots_per_observable,
        blocks=blocks,
        copies_used=quadratic.copies_used,
        standard_error=quadratic.standard_error,
    )
