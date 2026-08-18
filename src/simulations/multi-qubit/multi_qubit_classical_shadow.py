from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from multi_qubit_pauli import pauli_basis
from multi_qubit_state import (
    HILBERT_DIMENSION,
    NUM_QUBITS,
    validate_density_matrix,
)


EXPECTED_STABILIZER_STATE_COUNT = 1080

_HADAMARD = np.array(
    [[1.0, 1.0], [1.0, -1.0]],
    dtype=np.complex128,
) / np.sqrt(2.0)
_PHASE = np.array(
    [[1.0, 0.0], [0.0, 1.0j]],
    dtype=np.complex128,
)


@dataclass(frozen=True)
class GlobalCliffordEstimate:
    """Squared-distance estimate from the global Clifford shadow ensemble."""

    h_hat: float
    exact_value: float
    block_values: tuple[float, ...]
    block_standard_errors: tuple[float, ...]
    snapshots_per_batch: int
    blocks: int
    copies_used: int
    standard_error: float


def _apply_single_qubit_gate(
    state: np.ndarray,
    gate: np.ndarray,
    qubit: int,
) -> np.ndarray:
    """Apply one single-qubit matrix in little-endian state-vector ordering."""
    output = np.array(state, copy=True)
    bit = 1 << qubit
    for lower_index in range(HILBERT_DIMENSION):
        if lower_index & bit:
            continue
        upper_index = lower_index | bit
        lower_amplitude = state[lower_index]
        upper_amplitude = state[upper_index]
        output[lower_index] = gate[0, 0] * lower_amplitude + gate[0, 1] * upper_amplitude
        output[upper_index] = gate[1, 0] * lower_amplitude + gate[1, 1] * upper_amplitude
    return output


def _apply_cnot(state: np.ndarray, control: int, target: int) -> np.ndarray:
    """Apply a CNOT in little-endian state-vector ordering."""
    output = np.empty_like(state)
    control_bit = 1 << control
    target_bit = 1 << target
    for basis_index, amplitude in enumerate(state):
        output_index = basis_index ^ target_bit if basis_index & control_bit else basis_index
        output[output_index] = amplitude
    return output


def _canonical_state_key(state: np.ndarray) -> tuple[float, ...]:
    """Return a numerical key that identifies a state up to global phase."""
    nonzero = np.flatnonzero(np.abs(state) > 1.0e-10)
    if nonzero.size == 0:
        raise ValueError("A quantum state cannot be the zero vector.")
    reference = state[nonzero[0]]
    canonical = state * np.exp(-1.0j * np.angle(reference))
    canonical[np.abs(canonical) < 1.0e-13] = 0.0
    rounded_real = np.round(np.real(canonical), 12)
    rounded_imaginary = np.round(np.imag(canonical), 12)
    return tuple(np.concatenate((rounded_real, rounded_imaginary)))


@lru_cache(maxsize=1)
def stabilizer_state_vectors() -> np.ndarray:
    """Enumerate the complete orbit of three-qubit stabilizer states."""
    initial = np.zeros(HILBERT_DIMENSION, dtype=np.complex128)
    initial[0] = 1.0
    states: dict[tuple[float, ...], np.ndarray] = {_canonical_state_key(initial): initial}
    pending = deque([initial])
    while pending:
        state = pending.popleft()
        candidates = []
        for qubit in range(NUM_QUBITS):
            candidates.append(_apply_single_qubit_gate(state, _HADAMARD, qubit))
            candidates.append(_apply_single_qubit_gate(state, _PHASE, qubit))
        for control in range(NUM_QUBITS):
            for target in range(NUM_QUBITS):
                if control != target:
                    candidates.append(_apply_cnot(state, control, target))
        for candidate in candidates:
            key = _canonical_state_key(candidate)
            if key not in states:
                normalized = candidate / np.linalg.norm(candidate)
                states[key] = normalized
                pending.append(normalized)

    if len(states) != EXPECTED_STABILIZER_STATE_COUNT:
        raise RuntimeError(
            "The three-qubit Clifford orbit must contain exactly "
            f"{EXPECTED_STABILIZER_STATE_COUNT} stabilizer states."
        )
    vectors = np.stack(tuple(states.values()))
    vectors.setflags(write=False)
    return vectors


def classical_shadow_snapshot(stabilizer_state: np.ndarray) -> np.ndarray:
    """Construct the global Clifford snapshot associated with one outcome."""
    state = np.asarray(stabilizer_state, dtype=np.complex128)
    if state.shape != (HILBERT_DIMENSION,):
        raise ValueError(f"stabilizer_state must have shape ({HILBERT_DIMENSION},).")
    if not np.isclose(np.vdot(state, state), 1.0, atol=1.0e-11):
        raise ValueError("stabilizer_state must be normalized.")
    return (HILBERT_DIMENSION + 1.0) * np.outer(state, state.conj()) - np.eye(
        HILBERT_DIMENSION, dtype=np.complex128
    )


def global_clifford_outcome_probabilities(rho: np.ndarray) -> np.ndarray:
    """Return the exact snapshot probabilities for a uniform global Clifford."""
    matrix = validate_density_matrix(rho)
    states = stabilizer_state_vectors()
    overlaps = np.einsum(
        "si,ij,sj->s",
        states.conj(),
        matrix,
        states,
        optimize=True,
    )
    probabilities = HILBERT_DIMENSION * np.real(overlaps) / EXPECTED_STABILIZER_STATE_COUNT
    probabilities = np.clip(probabilities, 0.0, None)
    total = float(np.sum(probabilities))
    if not np.isclose(total, 1.0, atol=1.0e-10):
        raise RuntimeError("Global Clifford outcome probabilities must sum to one.")
    return probabilities / total


@lru_cache(maxsize=1)
def _snapshot_pauli_coordinates() -> np.ndarray:
    """Represent every possible snapshot in an orthonormal Pauli basis."""
    states = stabilizer_state_vectors()
    _, paulis = pauli_basis()
    expectations = np.einsum(
        "si,aij,sj->sa",
        states.conj(),
        paulis,
        states,
        optimize=True,
    )
    if np.max(np.abs(np.imag(expectations))) > 1.0e-10:
        raise RuntimeError("Stabilizer-state Pauli expectations must be real.")
    pauli_traces = np.zeros(HILBERT_DIMENSION**2)
    pauli_traces[0] = HILBERT_DIMENSION
    coordinates = ((HILBERT_DIMENSION + 1.0) * np.real(expectations) - pauli_traces) / np.sqrt(
        HILBERT_DIMENSION
    )
    coordinates.setflags(write=False)
    return coordinates


def _target_pauli_coordinates(target_state: np.ndarray) -> np.ndarray:
    """Represent a pure target projector in an orthonormal Pauli basis."""
    target = np.asarray(target_state, dtype=np.complex128)
    if target.shape != (HILBERT_DIMENSION,):
        raise ValueError(f"target_state must have shape ({HILBERT_DIMENSION},).")
    if not np.isclose(np.vdot(target, target), 1.0, atol=1.0e-11):
        raise ValueError("target_state must be normalized.")
    _, paulis = pauli_basis()
    expectations = np.einsum(
        "i,aij,j->a",
        target.conj(),
        paulis,
        target,
        optimize=True,
    )
    if np.max(np.abs(np.imag(expectations))) > 1.0e-10:
        raise RuntimeError("Target-state Pauli expectations must be real.")
    return np.real(expectations) / np.sqrt(HILBERT_DIMENSION)


def _sample_batch_moments(
    rng: np.random.Generator,
    probabilities: np.ndarray,
    centered_snapshot_coordinates: np.ndarray,
    snapshots: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample one shadow batch and return its mean and sample covariance."""
    counts = rng.multinomial(snapshots, probabilities)
    mean = counts @ centered_snapshot_coordinates / snapshots
    centered = centered_snapshot_coordinates - mean
    covariance = (centered.T @ (centered * counts[:, np.newaxis])) / (snapshots - 1)
    return mean, covariance


def estimate_independent_batch_inner_product_variance(
    first_mean: np.ndarray,
    first_sample_covariance: np.ndarray,
    second_mean: np.ndarray,
    second_sample_covariance: np.ndarray,
    *,
    samples_per_batch: int,
) -> float:
    """Estimate the variance of an inner product of independent batch means."""
    if samples_per_batch < 2:
        raise ValueError("samples_per_batch must be at least two.")
    first = np.asarray(first_mean, dtype=float)
    second = np.asarray(second_mean, dtype=float)
    first_covariance = np.asarray(first_sample_covariance, dtype=float)
    second_covariance = np.asarray(second_sample_covariance, dtype=float)
    if first.ndim != 1 or second.shape != first.shape:
        raise ValueError("The two batch means must be equal-length vectors.")
    expected_covariance_shape = (first.size, first.size)
    if (
        first_covariance.shape != expected_covariance_shape
        or second_covariance.shape != expected_covariance_shape
    ):
        raise ValueError("Each sample covariance must match the batch-mean dimension.")

    first_term = (second @ first_covariance @ second) / samples_per_batch
    second_term = (first @ second_covariance @ first) / samples_per_batch
    covariance_correction = np.sum(first_covariance * second_covariance) / samples_per_batch**2
    return float(first_term + second_term - covariance_correction)


def estimate_squared_distance_global_clifford(
    rho: np.ndarray,
    target_state: np.ndarray,
    *,
    snapshots_per_batch: int,
    blocks: int,
    seed: int,
) -> GlobalCliffordEstimate:
    """Estimate tr[(rho-P)^2] from two independent global Clifford batches."""
    matrix = validate_density_matrix(rho)
    target_coordinates = _target_pauli_coordinates(target_state)
    if snapshots_per_batch < 2:
        raise ValueError("snapshots_per_batch must be at least two.")
    if blocks <= 0 or blocks % 2 == 0:
        raise ValueError("blocks must be a positive odd integer.")

    snapshot_coordinates = _snapshot_pauli_coordinates()
    centered_snapshot_coordinates = snapshot_coordinates - target_coordinates
    probabilities = global_clifford_outcome_probabilities(matrix)
    state_coordinates = np.einsum(
        "aij,ji->a",
        pauli_basis()[1],
        matrix,
        optimize=True,
    )
    if np.max(np.abs(np.imag(state_coordinates))) > 1.0e-10:
        raise RuntimeError("State Pauli expectations must be real.")
    difference_coordinates = (
        np.real(state_coordinates) / np.sqrt(HILBERT_DIMENSION) - target_coordinates
    )
    exact_value = float(difference_coordinates @ difference_coordinates)

    rng = np.random.default_rng(seed)
    block_values: list[float] = []
    block_standard_errors: list[float] = []
    for _ in range(blocks):
        first_mean, first_covariance = _sample_batch_moments(
            rng,
            probabilities,
            centered_snapshot_coordinates,
            snapshots_per_batch,
        )
        second_mean, second_covariance = _sample_batch_moments(
            rng,
            probabilities,
            centered_snapshot_coordinates,
            snapshots_per_batch,
        )
        block_values.append(float(first_mean @ second_mean))

        estimated_variance = estimate_independent_batch_inner_product_variance(
            first_mean,
            first_covariance,
            second_mean,
            second_covariance,
            samples_per_batch=snapshots_per_batch,
        )
        block_standard_errors.append(float(np.sqrt(max(0.0, estimated_variance))))

    values = tuple(block_values)
    errors = tuple(block_standard_errors)
    if blocks == 1:
        standard_error = errors[0]
    else:
        standard_error = float(
            np.sqrt(np.pi / (2.0 * blocks)) * np.sqrt(np.mean(np.square(errors)))
        )
    return GlobalCliffordEstimate(
        h_hat=float(np.median(values)),
        exact_value=exact_value,
        block_values=values,
        block_standard_errors=errors,
        snapshots_per_batch=snapshots_per_batch,
        blocks=blocks,
        copies_used=2 * snapshots_per_batch * blocks,
        standard_error=standard_error,
    )
