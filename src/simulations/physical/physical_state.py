from __future__ import annotations

import numpy as np


def rotation_resource_basis(theta: float) -> tuple[np.ndarray, np.ndarray]:
    """Return |m_theta> and Z|m_theta> in the computational basis."""
    phase = np.exp(1j * theta)
    target = np.array([phase, np.conj(phase)], dtype=np.complex128) / np.sqrt(2.0)
    orthogonal = np.array([phase, -np.conj(phase)], dtype=np.complex128) / np.sqrt(2.0)
    return target, orthogonal


def physical_resource_density_matrix(
    theta: float,
    fidelity: float,
    coherence: complex,
) -> np.ndarray:
    """Construct rho=[[F,c],[c*,1-F]] in the target resource-state basis."""
    if not 0.0 <= fidelity <= 1.0:
        raise ValueError("fidelity must satisfy 0 <= fidelity <= 1.")
    if abs(coherence) ** 2 > fidelity * (1.0 - fidelity) + 1.0e-14:
        raise ValueError("coherence violates positivity: |c|^2 must not exceed F(1-F).")

    target, orthogonal = rotation_resource_basis(theta)
    basis = np.column_stack((target, orthogonal))
    target_basis_rho = np.array(
        [[fidelity, coherence], [np.conj(coherence), 1.0 - fidelity]],
        dtype=np.complex128,
    )
    rho = basis @ target_basis_rho @ basis.conj().T
    return validate_density_matrix(rho)


def validate_density_matrix(rho: np.ndarray) -> np.ndarray:
    """Validate and return a normalized one-qubit density matrix."""
    matrix = np.asarray(rho, dtype=np.complex128)
    if matrix.shape != (2, 2):
        raise ValueError("rho must be a 2x2 one-qubit density matrix.")
    if not np.allclose(matrix, matrix.conj().T, atol=1.0e-12):
        raise ValueError("rho must be Hermitian.")
    if not np.isclose(np.trace(matrix), 1.0, atol=1.0e-12):
        raise ValueError("rho must have unit trace.")
    if np.linalg.eigvalsh(matrix).min() < -1.0e-12:
        raise ValueError("rho must be positive semidefinite.")
    return np.array(matrix, copy=True)


def target_fidelity(rho: np.ndarray, theta: float) -> float:
    """Return <m_theta|rho|m_theta>."""
    matrix = validate_density_matrix(rho)
    target, _ = rotation_resource_basis(theta)
    return float(np.real(np.vdot(target, matrix @ target)))
