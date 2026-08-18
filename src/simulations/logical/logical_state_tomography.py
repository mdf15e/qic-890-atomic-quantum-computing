from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.simulations.logical.logical_coherence import LogicalPauliEstimate, PAULI_BASES
from src.simulations.physical.physical_state_tomography import (
    density_matrix_from_pauli_means,
    fidelity_from_pauli_means,
    tomography_infidelity_standard_error,
)


STATE_TOMOGRAPHY_BACKEND = "rust"


@dataclass(frozen=True)
class LogicalStateTomographyEstimate:
    """Logical one-qubit state tomography after code-space projection."""

    x: LogicalPauliEstimate
    y: LogicalPauliEstimate
    z: LogicalPauliEstimate
    density_matrix_hat: np.ndarray
    fidelity_hat_raw: float
    fidelity_hat_physical: float
    infidelity_hat: float
    infidelity_standard_error: float

    @property
    def raw_copies_used(self) -> int:
        """Return the total number of attempted logical resource preparations."""
        return self.x.raw_attempts + self.y.raw_attempts + self.z.raw_attempts

    @property
    def accepted_copies_used(self) -> int:
        """Return the number of resource states accepted across all three bases."""
        return (
            self.x.projection_accepted_count
            + self.y.projection_accepted_count
            + self.z.projection_accepted_count
        )

    @property
    def physical_projection_applied(self) -> bool:
        """Return whether the reported fidelity required clipping to the unit interval."""
        return not np.isclose(self.fidelity_hat_raw, self.fidelity_hat_physical)


def combine_logical_tomography_estimates(
    x: LogicalPauliEstimate,
    y: LogicalPauliEstimate,
    z: LogicalPauliEstimate,
    theta: float,
) -> LogicalStateTomographyEstimate:
    """Reconstruct logical density matrix and target fidelity from X/Y/Z data."""
    estimates = (x, y, z)
    for expected_basis, estimate in zip(PAULI_BASES, estimates, strict=True):
        if estimate.basis != expected_basis:
            raise ValueError(f"expected {expected_basis} estimate, got {estimate.basis}.")
        if estimate.projection_accepted_count <= 0:
            raise ValueError("each logical Pauli basis requires at least one accepted shot.")

    density_matrix_hat = density_matrix_from_pauli_means(x.mean, y.mean, z.mean)
    fidelity_hat_raw = fidelity_from_pauli_means(x.mean, y.mean, z.mean, theta)
    fidelity_hat_physical = float(np.clip(fidelity_hat_raw, 0.0, 1.0))
    standard_error = tomography_infidelity_standard_error(
        x.mean,
        y.mean,
        theta,
        x.projection_accepted_count,
        y.projection_accepted_count,
    )
    return LogicalStateTomographyEstimate(
        x=x,
        y=y,
        z=z,
        density_matrix_hat=density_matrix_hat,
        fidelity_hat_raw=fidelity_hat_raw,
        fidelity_hat_physical=fidelity_hat_physical,
        infidelity_hat=1.0 - fidelity_hat_physical,
        infidelity_standard_error=standard_error,
    )
