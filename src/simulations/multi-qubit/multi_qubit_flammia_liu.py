from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from multi_qubit_pauli import pauli_basis, pauli_expectation_values
from multi_qubit_state import HILBERT_DIMENSION, validate_density_matrix


@dataclass(frozen=True)
class FlammiaLiuEstimate:
    """Fixed-copy direct-fidelity estimate for a pure three-qubit target."""

    copy_budget: int
    basis_counts: Mapping[str, int]
    fidelity_hat_raw: float
    fidelity_hat_physical: float
    infidelity_hat: float
    infidelity_standard_error: float

    @property
    def copies_used(self) -> int:
        """Return the exact number of measured resource states."""
        return sum(self.basis_counts.values())


def target_pauli_means(target_state: np.ndarray) -> np.ndarray:
    """Return all Pauli expectation values of the pure target state."""
    target = np.asarray(target_state, dtype=np.complex128)
    if target.shape != (HILBERT_DIMENSION,):
        raise ValueError(f"target_state must have shape ({HILBERT_DIMENSION},).")
    if not np.isclose(np.vdot(target, target), 1.0, atol=1.0e-11):
        raise ValueError("target_state must be normalized.")
    _, paulis = pauli_basis()
    means = np.einsum("i,aij,j->a", target.conj(), paulis, target, optimize=True)
    if np.max(np.abs(np.imag(means))) > 1.0e-10:
        raise ValueError("Pure-state Pauli expectations must be real.")
    real_means = np.real(means)
    real_means[np.abs(real_means) < 1.0e-14] = 0.0
    return real_means


def nonidentity_relevance_distribution(target_state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the nonzero Pauli indices and conditional Flammia-Liu probabilities."""
    means = target_pauli_means(target_state)
    nonidentity_indices = np.flatnonzero(np.abs(means[1:]) > 0.0) + 1
    weights = means[nonidentity_indices] ** 2
    expected_weight = HILBERT_DIMENSION - 1.0
    if not np.isclose(np.sum(weights), expected_weight, atol=1.0e-10):
        raise RuntimeError("nonidentity pure-state Pauli weights must sum to D - 1.")
    return nonidentity_indices, weights / expected_weight


def estimate_flammia_liu_fidelity_fixed_budget(
    rho: np.ndarray,
    target_state: np.ndarray,
    *,
    physical_copy_budget: int,
    seed: int,
) -> FlammiaLiuEstimate:
    """Run conditional relevance sampling with exactly the requested number of copies."""
    matrix = validate_density_matrix(rho)
    if not isinstance(physical_copy_budget, (int, np.integer)):
        raise TypeError("physical_copy_budget must be an integer.")
    copy_budget = int(physical_copy_budget)
    if copy_budget < 2:
        raise ValueError("physical_copy_budget must be at least two.")

    labels, _ = pauli_basis()
    target_means = target_pauli_means(target_state)
    state_means = pauli_expectation_values(matrix)
    indices, probabilities = nonidentity_relevance_distribution(target_state)
    rng = np.random.default_rng(seed)
    selected_counts = rng.multinomial(copy_budget, probabilities)

    scale = (HILBERT_DIMENSION - 1.0) / HILBERT_DIMENSION
    contribution_sum = 0.0
    contribution_squared_sum = 0.0
    basis_counts: dict[str, int] = {}
    for index, count in zip(indices, selected_counts, strict=True):
        shots = int(count)
        if shots == 0:
            continue
        plus_probability = 0.5 * (1.0 + float(np.clip(state_means[index], -1.0, 1.0)))
        plus_count = int(rng.binomial(shots, plus_probability))
        outcome_sum = 2 * plus_count - shots
        target_mean = target_means[index]
        contribution_sum += scale * outcome_sum / target_mean
        contribution_squared_sum += shots * (scale / target_mean) ** 2
        basis_counts[labels[index]] = shots

    contribution_mean = contribution_sum / copy_budget
    centered_sum_squares = contribution_squared_sum - contribution_sum**2 / copy_budget
    sample_variance = max(0.0, centered_sum_squares / (copy_budget - 1))
    standard_error = float(np.sqrt(sample_variance / copy_budget))
    fidelity_hat_raw = 1.0 / HILBERT_DIMENSION + contribution_mean
    fidelity_hat_physical = float(np.clip(fidelity_hat_raw, 0.0, 1.0))
    return FlammiaLiuEstimate(
        copy_budget=copy_budget,
        basis_counts=basis_counts,
        fidelity_hat_raw=fidelity_hat_raw,
        fidelity_hat_physical=fidelity_hat_physical,
        infidelity_hat=1.0 - fidelity_hat_physical,
        infidelity_standard_error=standard_error,
    )
