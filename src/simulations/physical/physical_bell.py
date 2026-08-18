from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qulacs import DensityMatrix, QuantumCircuit

from src.simulations.physical.physical_state import validate_density_matrix


@dataclass(frozen=True)
class BellEstimate:
    """Raw singlet-branch statistics from two independently prepared copies."""

    shots: int
    singlet_count: int

    @property
    def d_hat(self) -> float:
        return self.singlet_count / self.shots

    @property
    def copies_used(self) -> int:
        return 2 * self.shots


def build_bell_measurement_circuit() -> QuantumCircuit:
    """Build CNOT followed by control-H, mapping |Psi-> to outcome 11."""
    circuit = QuantumCircuit(2)
    circuit.add_CNOT_gate(0, 1)
    circuit.add_H_gate(0)
    return circuit


def _bell_output_density_matrix(rho: np.ndarray) -> np.ndarray:
    """Apply the complete Qulacs Bell measurement unitary to rho tensor rho."""
    matrix = validate_density_matrix(rho)
    state = DensityMatrix(2)
    state.load(np.kron(matrix, matrix))
    build_bell_measurement_circuit().update_quantum_state(state)
    return np.asarray(state.get_matrix(), dtype=np.complex128)


def exact_singlet_probability(rho: np.ndarray) -> float:
    """Return the Qulacs circuit probability of the joint Bell outcome 11."""
    output = _bell_output_density_matrix(rho)
    return float(np.real(output[3, 3]))


def estimate_singlet_probability(
    rho: np.ndarray,
    shots: int,
    seed: int,
) -> BellEstimate:
    """Sample complete Bell-measurement outcomes with Qulacs and estimate det(rho)."""
    if shots <= 0:
        raise ValueError("shots must be positive.")
    output = _bell_output_density_matrix(rho)
    state = DensityMatrix(2)
    state.load(output)
    samples = state.sampling(shots, seed)
    singlet_count = sum(sample == 0b11 for sample in samples)
    return BellEstimate(shots=shots, singlet_count=singlet_count)
