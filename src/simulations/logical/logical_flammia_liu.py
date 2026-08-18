from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from src.simulations.logical import logical
from src.simulations.logical.logical_coherence import PAULI_BASES, LogicalPauliEstimate
from src.simulations.physical.physical_ver2 import target_pauli_means


FLAMMIA_LIU_BACKEND = "rust"
RANDOM_SEED = logical.RUST_RANDOM_SEED
MEASURED_PAULI_BASES = ("X", "Y", "Z")


@dataclass(frozen=True)
class LogicalFlammiaLiuEstimate:
    """One fixed-budget DFE result obtained after logical-state projection."""

    basis_estimates: Mapping[str, LogicalPauliEstimate]
    raw_attempts_by_basis: Mapping[str, int]
    accepted_copies_by_basis: Mapping[str, int]
    minus_counts_by_basis: Mapping[str, int]
    raw_copy_budget: int
    fidelity_hat_raw: float
    fidelity_hat_physical: float
    infidelity_hat: float
    infidelity_standard_error: float
    backend: str

    @property
    def raw_copies_used(self) -> int:
        """Return the number of attempted logical resource-state preparations."""
        return sum(self.raw_attempts_by_basis.values())

    @property
    def accepted_copies_used(self) -> int:
        """Return the number of preparations that passed code-space projection."""
        return sum(self.accepted_copies_by_basis.values())

    @property
    def physical_projection_applied(self) -> bool:
        """Return whether the reported fidelity was clipped to the unit interval."""
        return not np.isclose(self.fidelity_hat_raw, self.fidelity_hat_physical)


def comparison_raw_copy_budget(
    bell_raw_attempts: int,
    pauli_raw_attempts_per_basis: int,
) -> int:
    """Return the proposed protocol's total number of raw resource copies."""
    if bell_raw_attempts <= 0:
        raise ValueError("bell_raw_attempts must be positive.")
    if pauli_raw_attempts_per_basis <= 0:
        raise ValueError("pauli_raw_attempts_per_basis must be positive.")
    return (2 * bell_raw_attempts) + (len(PAULI_BASES) * pauli_raw_attempts_per_basis)


def resolve_flammia_liu_raw_copy_budget(
    bell_raw_attempts: int,
    pauli_raw_attempts_per_basis: int,
    requested_raw_copies: int | None,
) -> int:
    """Return the explicit DFE budget or match it to the proposed protocol."""
    proposed_copies = comparison_raw_copy_budget(
        bell_raw_attempts,
        pauli_raw_attempts_per_basis,
    )
    if requested_raw_copies is None:
        return proposed_copies
    if not isinstance(requested_raw_copies, (int, np.integer)):
        raise TypeError("requested_raw_copies must be an integer.")
    copy_budget = int(requested_raw_copies)
    if copy_budget < 2:
        raise ValueError("requested_raw_copies must be at least two.")
    return copy_budget


def logical_flammia_liu_relevance_distribution(theta: float) -> dict[str, float]:
    """Return the target-conditioned nonidentity Pauli relevance distribution."""
    means = target_pauli_means(theta)
    weights = np.asarray(
        [means[basis] ** 2 for basis in MEASURED_PAULI_BASES],
        dtype=float,
    )
    normalization = float(np.sum(weights))
    if not np.isclose(normalization, 1.0, atol=1.0e-12):
        raise RuntimeError("the nonidentity target Pauli weights must sum to one.")
    return {
        basis: float(weight / normalization)
        for basis, weight in zip(MEASURED_PAULI_BASES, weights, strict=True)
    }


def allocate_flammia_liu_raw_attempts(
    theta: float,
    total_raw_copies: int,
    *,
    seed: int | None,
) -> dict[str, int]:
    """Allocate every raw copy according to the Flammia-Liu relevance weights."""
    if not isinstance(total_raw_copies, (int, np.integer)):
        raise TypeError("total_raw_copies must be an integer.")
    copy_budget = int(total_raw_copies)
    if copy_budget < 2:
        raise ValueError("total_raw_copies must be at least two.")

    relevance = logical_flammia_liu_relevance_distribution(theta)
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(
        copy_budget,
        [relevance[basis] for basis in MEASURED_PAULI_BASES],
    )
    return {basis: int(count) for basis, count in zip(MEASURED_PAULI_BASES, counts, strict=True)}


def estimate_logical_flammia_liu_fidelity(
    *,
    theta: float,
    resource_error_rate: float,
    total_raw_copies: int,
    operation_error_rate: float = 0.0,
    projection_error_rate: float | None = None,
    readout_error_rate: float = 0.0,
    backend: str = FLAMMIA_LIU_BACKEND,
    seed: int | None = RANDOM_SEED,
    pauli_estimator: Callable[..., LogicalPauliEstimate] | None = None,
) -> LogicalFlammiaLiuEstimate:
    """Estimate projected logical-state fidelity with fixed-budget DFE."""
    if not 0.0 <= resource_error_rate <= 1.0:
        raise ValueError("resource_error_rate must satisfy 0 <= value <= 1.")
    if not 0.0 <= operation_error_rate <= 1.0:
        raise ValueError("operation_error_rate must satisfy 0 <= value <= 1.")
    if projection_error_rate is None:
        projection_error_rate = operation_error_rate
    if not 0.0 <= projection_error_rate <= 1.0:
        raise ValueError("projection_error_rate must satisfy 0 <= value <= 1.")
    if not 0.0 <= readout_error_rate <= 1.0:
        raise ValueError("readout_error_rate must satisfy 0 <= value <= 1.")
    if pauli_estimator is None:
        pauli_estimator = logical.estimate_logical_pauli_basis

    if seed is None:
        allocation_seed = None
        basis_seeds: dict[str, int | None] = dict.fromkeys(MEASURED_PAULI_BASES)
    else:
        generated_seeds = np.random.SeedSequence(seed).generate_state(4, dtype=np.uint64)
        allocation_seed = int(generated_seeds[0])
        basis_seeds = {
            basis: int(basis_seed)
            for basis, basis_seed in zip(
                MEASURED_PAULI_BASES,
                generated_seeds[1:],
                strict=True,
            )
        }

    raw_attempts_by_basis = allocate_flammia_liu_raw_attempts(
        theta,
        total_raw_copies,
        seed=allocation_seed,
    )
    basis_estimates: dict[str, LogicalPauliEstimate] = {}
    accepted_copies_by_basis = dict.fromkeys(MEASURED_PAULI_BASES, 0)
    minus_counts_by_basis = dict.fromkeys(MEASURED_PAULI_BASES, 0)

    for basis in MEASURED_PAULI_BASES:
        raw_attempts = raw_attempts_by_basis[basis]
        if raw_attempts == 0:
            continue
        estimate = pauli_estimator(
            theta=theta,
            resource_error_rate=resource_error_rate,
            basis=basis,
            raw_attempts=raw_attempts,
            operation_error_rate=operation_error_rate,
            projection_error_rate=projection_error_rate,
            readout_error_rate=readout_error_rate,
            backend=backend,
            seed=basis_seeds[basis],
        )
        basis_estimates[basis] = estimate
        accepted_copies_by_basis[basis] = estimate.projection_accepted_count
        minus_counts_by_basis[basis] = estimate.minus_count

    accepted_copies = sum(accepted_copies_by_basis.values())
    if accepted_copies < 2:
        raise RuntimeError("DFE requires at least two resource states after projection.")

    # Projection precedes the basis-dependent destructive measurement, so conditioning
    # on projection acceptance preserves the relevance distribution.
    target_means = target_pauli_means(theta)
    contribution_sum = 0.0
    contribution_squared_sum = 0.0
    for basis in MEASURED_PAULI_BASES:
        accepted = accepted_copies_by_basis[basis]
        if accepted == 0:
            continue
        target_mean = target_means[basis]
        if np.isclose(target_mean, 0.0, atol=1.0e-15):
            raise RuntimeError("a zero-relevance Pauli observable produced accepted samples.")
        outcome_sum = accepted - (2 * minus_counts_by_basis[basis])
        contribution_sum += outcome_sum / (2.0 * target_mean)
        contribution_squared_sum += accepted / (4.0 * target_mean**2)

    contribution_mean = contribution_sum / accepted_copies
    centered_sum_squares = contribution_squared_sum - ((contribution_sum**2) / accepted_copies)
    sample_variance = max(0.0, centered_sum_squares / (accepted_copies - 1))
    standard_error = float(np.sqrt(sample_variance / accepted_copies))
    fidelity_hat_raw = 0.5 + contribution_mean
    fidelity_hat_physical = float(np.clip(fidelity_hat_raw, 0.0, 1.0))

    return LogicalFlammiaLiuEstimate(
        basis_estimates=basis_estimates,
        raw_attempts_by_basis=raw_attempts_by_basis,
        accepted_copies_by_basis=accepted_copies_by_basis,
        minus_counts_by_basis=minus_counts_by_basis,
        raw_copy_budget=int(total_raw_copies),
        fidelity_hat_raw=fidelity_hat_raw,
        fidelity_hat_physical=fidelity_hat_physical,
        infidelity_hat=1.0 - fidelity_hat_physical,
        infidelity_standard_error=standard_error,
        backend=backend,
    )
