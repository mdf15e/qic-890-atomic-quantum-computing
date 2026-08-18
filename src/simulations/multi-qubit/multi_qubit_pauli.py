from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np

from multi_qubit_state import NUM_QUBITS, validate_density_matrix


_SINGLE_QUBIT_PAULIS = {
    "I": np.eye(2, dtype=np.complex128),
    "X": np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128),
    "Y": np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128),
    "Z": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128),
}


@lru_cache(maxsize=1)
def pauli_basis() -> tuple[tuple[str, ...], np.ndarray]:
    """Return all phase-free Pauli strings in Qulacs little-endian ordering."""
    labels = tuple("".join(symbols) for symbols in product("IXYZ", repeat=NUM_QUBITS))
    matrices = []
    for label in labels:
        matrix = np.array([[1.0]], dtype=np.complex128)
        for symbol in reversed(label):
            matrix = np.kron(matrix, _SINGLE_QUBIT_PAULIS[symbol])
        matrices.append(matrix)
    return labels, np.stack(matrices)


def pauli_expectation_values(rho: np.ndarray) -> np.ndarray:
    """Return the expectation value of every three-qubit Pauli string."""
    matrix = validate_density_matrix(rho)
    _, paulis = pauli_basis()
    means = np.einsum("aij,ji->a", paulis, matrix, optimize=True)
    if np.max(np.abs(np.imag(means))) > 1.0e-10:
        raise ValueError("Hermitian Pauli expectations must be real.")
    return np.clip(np.real(means), -1.0, 1.0)
