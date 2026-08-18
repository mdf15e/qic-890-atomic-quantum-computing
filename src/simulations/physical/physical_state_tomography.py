from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from src.simulations.physical.physical_coherence import (
    PAULI_BASES,
    PauliEstimate,
    estimate_pauli_mean,
)
from src.simulations.physical.physical_plot import FidelitySweepResult
from src.simulations.physical.physical_state import (
    physical_resource_density_matrix,
    target_fidelity,
)


@dataclass(frozen=True)
class StateTomographyEstimate:
    """Linear-inversion one-qubit tomography and target-fidelity estimate."""

    x: PauliEstimate
    y: PauliEstimate
    z: PauliEstimate
    density_matrix_hat: np.ndarray
    fidelity_hat_raw: float
    fidelity_hat_physical: float
    infidelity_hat: float
    infidelity_standard_error: float

    @property
    def copies_used(self) -> int:
        """Return the total number of independently measured resource copies."""
        return self.x.shots + self.y.shots + self.z.shots

    @property
    def physical_projection_applied(self) -> bool:
        """Return whether the reported fidelity required clipping to the unit interval."""
        return not np.isclose(self.fidelity_hat_raw, self.fidelity_hat_physical)


def density_matrix_from_pauli_means(x_mean: float, y_mean: float, z_mean: float) -> np.ndarray:
    """Reconstruct a one-qubit density matrix by unconstrained linear inversion."""
    for name, value in (("x_mean", x_mean), ("y_mean", y_mean), ("z_mean", z_mean)):
        if not np.isfinite(value) or not -1.0 <= value <= 1.0:
            raise ValueError(f"{name} must be finite and lie in [-1, 1].")
    return 0.5 * np.array(
        [
            [1.0 + z_mean, x_mean - (1j * y_mean)],
            [x_mean + (1j * y_mean), 1.0 - z_mean],
        ],
        dtype=np.complex128,
    )


def fidelity_from_pauli_means(
    x_mean: float,
    y_mean: float,
    z_mean: float,
    theta: float,
) -> float:
    """Return the target-state fidelity implied by tomographic Pauli means."""
    density_matrix = density_matrix_from_pauli_means(x_mean, y_mean, z_mean)
    phase = np.exp(1j * theta)
    target = np.array([phase, np.conj(phase)], dtype=np.complex128) / np.sqrt(2.0)
    return float(np.real(np.vdot(target, density_matrix @ target)))


def allocate_tomography_shots(total_copies: int) -> dict[str, int]:
    """Distribute an arbitrary total copy budget across X, Y, and Z measurements."""
    if not isinstance(total_copies, (int, np.integer)) or total_copies < len(PAULI_BASES):
        raise ValueError("total_copies must be an integer of at least three.")
    quotient, remainder = divmod(int(total_copies), len(PAULI_BASES))
    return {basis: quotient + int(index < remainder) for index, basis in enumerate(PAULI_BASES)}


def tomography_infidelity_standard_error(
    x_mean: float,
    y_mean: float,
    theta: float,
    x_shots: int,
    y_shots: int,
) -> float:
    """Propagate independent X/Y sampling variance to the target infidelity."""
    if x_shots <= 0 or y_shots <= 0:
        raise ValueError("x_shots and y_shots must be positive.")
    if not -1.0 <= x_mean <= 1.0 or not -1.0 <= y_mean <= 1.0:
        raise ValueError("Pauli means must lie in [-1, 1].")
    x_weight = float(np.cos(2.0 * theta))
    y_weight = float(np.sin(2.0 * theta))
    variance = 0.25 * (
        (x_weight**2) * (1.0 - x_mean**2) / x_shots + (y_weight**2) * (1.0 - y_mean**2) / y_shots
    )
    return float(np.sqrt(max(0.0, variance)))


def estimate_state_tomography(
    rho: np.ndarray,
    theta: float,
    shots_by_basis: Mapping[str, int],
    seed: int,
    readout_error_rate: float = 0.0,
) -> StateTomographyEstimate:
    """Estimate a one-qubit state from independent noisy X/Y/Z readout samples."""
    if set(shots_by_basis) != set(PAULI_BASES):
        raise ValueError(f"shots_by_basis must contain exactly {PAULI_BASES}.")
    if any(
        not isinstance(shots_by_basis[basis], (int, np.integer)) or shots_by_basis[basis] <= 0
        for basis in PAULI_BASES
    ):
        raise ValueError("each Pauli-basis shot count must be a positive integer.")
    basis_seeds = np.random.SeedSequence(seed).generate_state(len(PAULI_BASES), dtype=np.uint32)
    estimates = {
        basis: estimate_pauli_mean(
            rho,
            basis,
            int(shots_by_basis[basis]),
            int(basis_seed),
            readout_error_rate=readout_error_rate,
        )
        for basis, basis_seed in zip(PAULI_BASES, basis_seeds, strict=True)
    }
    density_matrix_hat = density_matrix_from_pauli_means(
        estimates["X"].mean,
        estimates["Y"].mean,
        estimates["Z"].mean,
    )
    fidelity_hat_raw = fidelity_from_pauli_means(
        estimates["X"].mean,
        estimates["Y"].mean,
        estimates["Z"].mean,
        theta,
    )
    fidelity_hat_physical = float(np.clip(fidelity_hat_raw, 0.0, 1.0))
    standard_error = tomography_infidelity_standard_error(
        estimates["X"].mean,
        estimates["Y"].mean,
        theta,
        estimates["X"].shots,
        estimates["Y"].shots,
    )
    return StateTomographyEstimate(
        x=estimates["X"],
        y=estimates["Y"],
        z=estimates["Z"],
        density_matrix_hat=density_matrix_hat,
        fidelity_hat_raw=fidelity_hat_raw,
        fidelity_hat_physical=fidelity_hat_physical,
        infidelity_hat=1.0 - fidelity_hat_physical,
        infidelity_standard_error=standard_error,
    )


def run_state_tomography_sweep(
    theta_over_pi_values: Sequence[float],
    *,
    resource_infidelity: float,
    coherence_fraction: float,
    coherence_phase: float,
    total_copies: int,
    seed: int,
    readout_error_rate: float = 0.0,
) -> FidelitySweepResult:
    """Run physical state tomography over selected target angles."""
    theta_values = np.asarray(theta_over_pi_values, dtype=float)
    if theta_values.ndim != 1 or theta_values.size == 0:
        raise ValueError("theta_over_pi_values must be a nonempty one-dimensional sequence.")
    if not 0.0 <= resource_infidelity <= 0.5:
        raise ValueError("resource_infidelity must satisfy 0 <= value <= 1/2.")
    shots_by_basis = allocate_tomography_shots(total_copies)

    fidelity = 1.0 - resource_infidelity
    coherence = (
        coherence_fraction * np.sqrt(fidelity * resource_infidelity) * np.exp(1j * coherence_phase)
    )
    sweep_seeds = np.random.SeedSequence(seed).generate_state(theta_values.size, dtype=np.uint32)
    true_infidelities = np.empty(theta_values.size)
    estimated_infidelities = np.empty(theta_values.size)
    standard_errors = np.empty(theta_values.size)

    for index, theta_over_pi in enumerate(theta_values):
        theta = float(theta_over_pi * np.pi)
        rho = physical_resource_density_matrix(theta, fidelity, coherence)
        estimate = estimate_state_tomography(
            rho,
            theta,
            shots_by_basis,
            int(sweep_seeds[index]),
            readout_error_rate=readout_error_rate,
        )
        true_infidelities[index] = 1.0 - target_fidelity(rho, theta)
        estimated_infidelities[index] = estimate.infidelity_hat
        standard_errors[index] = estimate.infidelity_standard_error

    return FidelitySweepResult(
        theta_over_pi=theta_values,
        true_infidelities=true_infidelities,
        estimated_infidelities=estimated_infidelities,
        infidelity_standard_errors=standard_errors,
    )
