from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qulacs import DensityMatrix, QuantumCircuit

from src.simulations.physical.physical_state import validate_density_matrix


PAULI_BASES = ("X", "Y", "Z")


@dataclass(frozen=True)
class PauliEstimate:
    """One physical Pauli measurement result."""

    basis: str
    shots: int
    minus_count: int

    @property
    def mean(self) -> float:
        return 1.0 - (2.0 * self.minus_count / self.shots)


@dataclass(frozen=True)
class CoherenceEstimate:
    """Pauli estimates and the resulting coherent contribution."""

    x: PauliEstimate
    y: PauliEstimate
    z: PauliEstimate
    a_hat: float
    coherence_squared_plugin: float
    coherence_squared_unbiased: float

    @property
    def copies_used(self) -> int:
        return self.x.shots + self.y.shots + self.z.shots


def build_pauli_measurement_circuit(basis: str) -> QuantumCircuit:
    """Build the basis rotation preceding a terminal computational-basis measurement."""
    normalized_basis = basis.upper()
    if normalized_basis not in PAULI_BASES:
        raise ValueError(f"basis must be one of {PAULI_BASES}.")

    circuit = QuantumCircuit(1)
    if normalized_basis == "X":
        circuit.add_H_gate(0)
    elif normalized_basis == "Y":
        circuit.add_Sdag_gate(0)
        circuit.add_H_gate(0)
    return circuit


def _pauli_output_density_matrix(rho: np.ndarray, basis: str) -> np.ndarray:
    matrix = validate_density_matrix(rho)
    state = DensityMatrix(1)
    state.load(matrix)
    build_pauli_measurement_circuit(basis).update_quantum_state(state)
    return np.asarray(state.get_matrix(), dtype=np.complex128)


def exact_pauli_mean(rho: np.ndarray, basis: str) -> float:
    """Return the exact Qulacs expectation of X, Y, or Z."""
    output = _pauli_output_density_matrix(rho, basis)
    return float(np.real(output[0, 0] - output[1, 1]))


def exact_coherence_squared(rho: np.ndarray, theta: float) -> float:
    """Return the coherent contribution reconstructed from exact Pauli means."""
    x_mean = exact_pauli_mean(rho, "X")
    y_mean = exact_pauli_mean(rho, "Y")
    z_mean = exact_pauli_mean(rho, "Z")
    rotated_mean = np.sin(2.0 * theta) * x_mean + np.cos(2.0 * theta) * y_mean
    return float(0.25 * (z_mean**2 + rotated_mean**2))


def estimate_pauli_mean(
    rho: np.ndarray,
    basis: str,
    shots: int,
    seed: int,
    readout_error_rate: float = 0.0,
) -> PauliEstimate:
    """Sample one Pauli basis with Qulacs and optional classical readout flips."""
    outcomes = sample_pauli_outcomes(
        rho,
        basis,
        shots,
        seed,
        readout_error_rate=readout_error_rate,
    )
    return PauliEstimate(
        basis=basis.upper(),
        shots=shots,
        minus_count=int(np.count_nonzero(outcomes == -1)),
    )


def sample_pauli_outcomes(
    rho: np.ndarray,
    basis: str,
    shots: int,
    seed: int,
    readout_error_rate: float = 0.0,
) -> np.ndarray:
    """Return independent physical Pauli outcomes as an array of plus or minus one."""
    if shots <= 0:
        raise ValueError("shots must be positive.")
    if not 0.0 <= readout_error_rate <= 1.0:
        raise ValueError("readout_error_rate must satisfy 0 <= value <= 1.")
    normalized_basis = basis.upper()
    output = _pauli_output_density_matrix(rho, normalized_basis)
    state = DensityMatrix(1)
    state.load(output)
    samples = np.asarray(state.sampling(shots, seed), dtype=np.int8)
    if readout_error_rate > 0.0:
        flips = np.random.default_rng(seed ^ 0xA5A5_A5A5).random(shots) < readout_error_rate
        samples = np.bitwise_xor(samples, flips.astype(np.int8))
    return 1 - (2 * samples)


def _unbiased_squared_pauli_mean(estimate: PauliEstimate) -> float:
    """Return the unbiased estimator of mu^2 for independent +/-1 outcomes."""
    if estimate.shots < 2:
        raise ValueError("at least two shots are required for unbiased squared means.")
    return (estimate.shots * (estimate.mean**2) - 1.0) / (estimate.shots - 1.0)


def combine_pauli_estimates(
    x: PauliEstimate,
    y: PauliEstimate,
    z: PauliEstimate,
    theta: float,
) -> CoherenceEstimate:
    """Combine independent X/Y/Z estimates into plug-in and unbiased |c|^2 estimates."""
    for expected_basis, estimate in zip(PAULI_BASES, (x, y, z), strict=True):
        if estimate.basis != expected_basis:
            raise ValueError(f"expected {expected_basis} estimate, got {estimate.basis}.")

    sin_weight = float(np.sin(2.0 * theta))
    cos_weight = float(np.cos(2.0 * theta))
    a_hat = sin_weight * x.mean + cos_weight * y.mean
    plugin = 0.25 * ((z.mean**2) + (a_hat**2))

    x_squared = _unbiased_squared_pauli_mean(x)
    y_squared = _unbiased_squared_pauli_mean(y)
    z_squared = _unbiased_squared_pauli_mean(z)
    a_squared_unbiased = (
        (sin_weight**2) * x_squared
        + (cos_weight**2) * y_squared
        + 2.0 * sin_weight * cos_weight * x.mean * y.mean
    )
    unbiased = 0.25 * (z_squared + a_squared_unbiased)

    return CoherenceEstimate(
        x=x,
        y=y,
        z=z,
        a_hat=a_hat,
        coherence_squared_plugin=plugin,
        coherence_squared_unbiased=unbiased,
    )


def estimate_coherence_squared(
    rho: np.ndarray,
    theta: float,
    shots_per_basis: int,
    seed: int,
    readout_error_rate: float = 0.0,
) -> CoherenceEstimate:
    """Estimate |c|^2 from independent Qulacs X/Y/Z measurement data."""
    if shots_per_basis < 2:
        raise ValueError("shots_per_basis must be at least two.")
    basis_seeds = np.random.SeedSequence(seed).generate_state(3, dtype=np.uint32)
    x = estimate_pauli_mean(
        rho,
        "X",
        shots_per_basis,
        int(basis_seeds[0]),
        readout_error_rate=readout_error_rate,
    )
    y = estimate_pauli_mean(
        rho,
        "Y",
        shots_per_basis,
        int(basis_seeds[1]),
        readout_error_rate=readout_error_rate,
    )
    z = estimate_pauli_mean(
        rho,
        "Z",
        shots_per_basis,
        int(basis_seeds[2]),
        readout_error_rate=readout_error_rate,
    )

    return combine_pauli_estimates(x, y, z, theta)
