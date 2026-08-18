import numpy as np
import pytest

from src.simulations.physical.physical_state import (
    physical_resource_density_matrix,
    rotation_resource_basis,
    target_fidelity,
    validate_density_matrix,
)


def test_rotation_resource_basis_is_orthonormal() -> None:
    """Verify that the target state and its Z-flipped partner form an orthonormal basis."""
    target, orthogonal = rotation_resource_basis(theta=0.37)

    assert np.vdot(target, target) == pytest.approx(1.0)
    assert np.vdot(orthogonal, orthogonal) == pytest.approx(1.0)
    assert np.vdot(target, orthogonal) == pytest.approx(0.0)
    np.testing.assert_allclose(orthogonal, np.array([target[0], -target[1]]))


def test_resource_density_matrix_has_requested_target_basis_entries() -> None:
    """Preserve the requested fidelity and coherence when constructing the state."""
    theta = 0.37
    fidelity = 0.91
    coherence = 0.12 + 0.08j
    rho = physical_resource_density_matrix(theta, fidelity, coherence)
    target, orthogonal = rotation_resource_basis(theta)
    basis = np.column_stack((target, orthogonal))
    target_basis_rho = basis.conj().T @ rho @ basis

    assert target_fidelity(rho, theta) == pytest.approx(fidelity)
    assert target_basis_rho[0, 0] == pytest.approx(fidelity)
    assert target_basis_rho[0, 1] == pytest.approx(coherence)
    assert np.linalg.eigvalsh(rho).min() >= -1.0e-12


@pytest.mark.parametrize("fidelity", [-0.01, 1.01])
def test_resource_density_matrix_rejects_invalid_fidelity(fidelity: float) -> None:
    """Reject fidelity values outside the physical interval from zero to one."""
    with pytest.raises(ValueError, match="0 <= fidelity <= 1"):
        physical_resource_density_matrix(theta=0.2, fidelity=fidelity, coherence=0.0)


def test_validate_density_matrix_returns_an_independent_copy() -> None:
    """Return a copy so callers cannot mutate the density matrix passed for validation."""
    rho = np.eye(2, dtype=np.complex128) / 2.0

    validated = validate_density_matrix(rho)
    validated[0, 0] = 0.25

    assert rho[0, 0] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("rho", "message"),
    [
        (np.eye(4) / 4.0, "2x2"),
        (np.array([[0.5, 0.2], [0.0, 0.5]]), "Hermitian"),
        (np.eye(2), "unit trace"),
        (np.diag([1.1, -0.1]), "positive semidefinite"),
    ],
    ids=["shape", "hermiticity", "trace", "positivity"],
)
def test_validate_density_matrix_rejects_invalid_inputs(
    rho: np.ndarray,
    message: str,
) -> None:
    """Reject matrices that violate any one-qubit density-matrix requirement."""
    with pytest.raises(ValueError, match=message):
        validate_density_matrix(rho)


def test_unphysical_coherence_is_rejected() -> None:
    """Reject coherence amplitudes that would make the density matrix non-positive."""
    with pytest.raises(ValueError, match="positivity"):
        physical_resource_density_matrix(theta=0.2, fidelity=0.95, coherence=0.3)
