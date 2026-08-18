from __future__ import annotations

import numpy as np

from multi_qubit_pauli import (
    pauli_basis,
    pauli_expectation_values,
)
from multi_qubit_state import target_state_vector


ANGLE_MULTIPLIERS = [1.0, 1.4, 1.8]


def test_pauli_basis_has_the_expected_hilbert_schmidt_normalization() -> None:
    """Verify orthogonality and normalization of all 64 three-qubit Pauli strings."""
    labels, paulis = pauli_basis()
    gram = np.einsum("aij,bji->ab", paulis, paulis)

    assert len(labels) == 64
    np.testing.assert_allclose(gram, 8.0 * np.eye(64), atol=1.0e-12)


def test_pauli_expectations_match_direct_matrix_traces() -> None:
    """Match the shared Pauli means to direct traces against a pure target state."""
    target = target_state_vector(0.07, ANGLE_MULTIPLIERS)
    rho = np.outer(target, target.conj())
    _, paulis = pauli_basis()
    direct = np.einsum("aij,ji->a", paulis, rho, optimize=True)

    np.testing.assert_allclose(
        pauli_expectation_values(rho),
        np.real(direct),
        atol=1.0e-12,
    )
