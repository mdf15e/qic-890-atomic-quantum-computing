from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qulacs import DensityMatrix, QuantumCircuit

from multi_qubit_state import NUM_QUBITS, validate_density_matrix


@dataclass(frozen=True)
class BellEstimate:
    """Blockwise statistics for the ideal global antisymmetric measurement."""

    d_hat: float
    block_values: tuple[float, ...]
    shots_per_block: int
    copies_used: int
    standard_error: float


def build_ideal_bell_measurement_circuit() -> QuantumCircuit:
    """Build pairwise ideal Bell measurements for two three-qubit registers."""
    circuit = QuantumCircuit(2 * NUM_QUBITS)
    for qubit in range(NUM_QUBITS):
        circuit.add_CNOT_gate(qubit, NUM_QUBITS + qubit)
        circuit.add_H_gate(qubit)
    return circuit


def _bell_output_density_matrix(rho: np.ndarray) -> np.ndarray:
    """Apply the noiseless Bell-measurement unitary to two independent copies."""
    matrix = validate_density_matrix(rho)
    state = DensityMatrix(2 * NUM_QUBITS)
    state.load(np.kron(matrix, matrix))
    build_ideal_bell_measurement_circuit().update_quantum_state(state)
    return np.asarray(state.get_matrix(), dtype=np.complex128)


def _is_global_antisymmetric(sample: int) -> bool:
    singlet_pairs = 0
    for qubit in range(NUM_QUBITS):
        first_bit = (sample >> qubit) & 1
        second_bit = (sample >> (NUM_QUBITS + qubit)) & 1
        singlet_pairs += first_bit & second_bit
    return singlet_pairs % 2 == 1


def exact_antisymmetric_probability_from_circuit(rho: np.ndarray) -> float:
    """Return the odd-singlet-parity probability of the ideal Bell circuit."""
    output = _bell_output_density_matrix(rho)
    diagonal = np.real(np.diag(output))
    return float(
        sum(
            probability
            for sample, probability in enumerate(diagonal)
            if _is_global_antisymmetric(sample)
        )
    )


def exact_antisymmetric_probability(rho: np.ndarray) -> float:
    """Return (1-tr(rho^2))/2 for two identical input copies."""
    matrix = validate_density_matrix(rho)
    purity = float(np.real(np.trace(matrix @ matrix)))
    return 0.5 * (1.0 - purity)


def estimate_antisymmetric_probability(
    rho: np.ndarray,
    *,
    shots_per_block: int,
    blocks: int,
    seed: int,
) -> BellEstimate:
    """Estimate d_- with an ideal Bell circuit and median-of-blocks aggregation."""
    if shots_per_block <= 0:
        raise ValueError("shots_per_block must be positive.")
    if blocks <= 0 or blocks % 2 == 0:
        raise ValueError("blocks must be a positive odd integer.")

    output = _bell_output_density_matrix(rho)
    state = DensityMatrix(2 * NUM_QUBITS)
    state.load(output)
    seeds = np.random.SeedSequence(seed).generate_state(blocks, dtype=np.uint32)
    block_values = []
    for block_seed in seeds:
        samples = state.sampling(shots_per_block, int(block_seed))
        count = sum(_is_global_antisymmetric(sample) for sample in samples)
        block_values.append(count / shots_per_block)
    values = tuple(float(value) for value in block_values)
    block_variances = [value * (1.0 - value) / shots_per_block for value in values]
    if blocks == 1:
        standard_error = float(np.sqrt(block_variances[0]))
    else:
        block_variance_mean = float(np.mean(block_variances))
        standard_error = float(np.sqrt(np.pi * block_variance_mean / (2.0 * blocks)))
    return BellEstimate(
        d_hat=float(np.median(values)),
        block_values=values,
        shots_per_block=shots_per_block,
        copies_used=2 * shots_per_block * blocks,
        standard_error=standard_error,
    )
