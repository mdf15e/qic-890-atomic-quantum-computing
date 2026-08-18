from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from qulacs import DensityMatrix, QuantumCircuit, QuantumState
from qulacs.gate import DepolarizingNoise, TwoQubitDepolarizingNoise


NUM_QUBITS = 3
HILBERT_DIMENSION = 2**NUM_QUBITS


@dataclass(frozen=True)
class ExactProtocolQuantities:
    """Exact terms in the multi-qubit fidelity identities."""

    fidelity: float
    infidelity: float
    d_minus: float
    squared_distance: float


def _validate_probability(value: float, name: str) -> float:
    probability = float(value)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"{name} must satisfy 0 <= {name} <= 1.")
    return probability


def _validate_angle_multipliers(angle_multipliers: Sequence[float]) -> tuple[float, ...]:
    multipliers = tuple(float(value) for value in angle_multipliers)
    if len(multipliers) != NUM_QUBITS:
        raise ValueError(f"angle_multipliers must contain exactly {NUM_QUBITS} values.")
    if not np.all(np.isfinite(multipliers)):
        raise ValueError("angle_multipliers must contain only finite values.")
    return multipliers


def validate_density_matrix(rho: np.ndarray) -> np.ndarray:
    """Validate and copy a three-qubit density matrix."""
    matrix = np.asarray(rho, dtype=np.complex128)
    expected_shape = (HILBERT_DIMENSION, HILBERT_DIMENSION)
    if matrix.shape != expected_shape:
        raise ValueError(f"rho must have shape {expected_shape}.")
    if not np.allclose(matrix, matrix.conj().T, atol=1.0e-11):
        raise ValueError("rho must be Hermitian.")
    if not np.isclose(np.trace(matrix), 1.0, atol=1.0e-11):
        raise ValueError("rho must have unit trace.")
    if np.linalg.eigvalsh(matrix).min() < -1.0e-10:
        raise ValueError("rho must be positive semidefinite.")
    return np.array(matrix, copy=True)


def build_resource_preparation_circuit(
    theta: float,
    angle_multipliers: Sequence[float],
    *,
    single_qubit_error_rate: float,
    cz_error_rate: float,
) -> QuantumCircuit:
    """Build the noisy preparation circuit for the three-qubit chain state."""
    multipliers = _validate_angle_multipliers(angle_multipliers)
    single_error = _validate_probability(single_qubit_error_rate, "single_qubit_error_rate")
    two_qubit_error = _validate_probability(cz_error_rate, "cz_error_rate")

    circuit = QuantumCircuit(NUM_QUBITS)
    for qubit, multiplier in enumerate(multipliers):
        circuit.add_H_gate(qubit)
        if single_error > 0.0:
            circuit.add_gate(DepolarizingNoise(qubit, single_error))
        circuit.add_RZ_gate(qubit, 2.0 * float(theta) * multiplier)
        if single_error > 0.0:
            circuit.add_gate(DepolarizingNoise(qubit, single_error))

    for control, target in ((0, 1), (1, 2)):
        circuit.add_CZ_gate(control, target)
        if two_qubit_error > 0.0:
            circuit.add_gate(TwoQubitDepolarizingNoise(control, target, two_qubit_error))
    return circuit


def target_state_vector(
    theta: float,
    angle_multipliers: Sequence[float],
) -> np.ndarray:
    """Return the ideal three-qubit target prepared by local rotations and two CZ gates."""
    circuit = build_resource_preparation_circuit(
        theta,
        angle_multipliers,
        single_qubit_error_rate=0.0,
        cz_error_rate=0.0,
    )
    state = QuantumState(NUM_QUBITS)
    state.set_zero_state()
    circuit.update_quantum_state(state)
    vector = np.asarray(state.get_vector(), dtype=np.complex128)
    return np.array(vector, copy=True)


def prepare_noisy_resource_density_matrix(
    theta: float,
    angle_multipliers: Sequence[float],
    *,
    single_qubit_error_rate: float,
    cz_error_rate: float,
) -> np.ndarray:
    """Prepare the resource state with one- and two-qubit depolarizing channels."""
    circuit = build_resource_preparation_circuit(
        theta,
        angle_multipliers,
        single_qubit_error_rate=single_qubit_error_rate,
        cz_error_rate=cz_error_rate,
    )
    state = DensityMatrix(NUM_QUBITS)
    state.set_zero_state()
    circuit.update_quantum_state(state)
    return validate_density_matrix(np.asarray(state.get_matrix(), dtype=np.complex128))


def exact_protocol_quantities(
    rho: np.ndarray,
    target_state: np.ndarray,
) -> ExactProtocolQuantities:
    """Evaluate every term in the exact multi-qubit fidelity relation."""
    matrix = validate_density_matrix(rho)
    target = np.asarray(target_state, dtype=np.complex128)
    if target.shape != (HILBERT_DIMENSION,):
        raise ValueError(f"target_state must have shape ({HILBERT_DIMENSION},).")
    norm = float(np.real(np.vdot(target, target)))
    if not np.isclose(norm, 1.0, atol=1.0e-11):
        raise ValueError("target_state must be normalized.")

    projector = np.outer(target, target.conj())
    difference = matrix - projector
    fidelity = float(np.clip(np.real(np.vdot(target, matrix @ target)), 0.0, 1.0))
    infidelity = 1.0 - fidelity
    squared_distance = float(max(0.0, np.real(np.trace(difference @ difference))))
    purity = float(np.real(np.trace(matrix @ matrix)))
    d_minus = float(np.clip(0.5 * (1.0 - purity), 0.0, 0.5))
    return ExactProtocolQuantities(
        fidelity=fidelity,
        infidelity=infidelity,
        d_minus=d_minus,
        squared_distance=squared_distance,
    )
