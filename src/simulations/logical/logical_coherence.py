from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import Measurement

from src.models.surface_code import SurfaceCode
from src.simulations.logical.logical_bell_ver3 import (
    decode_logical_x_readout,
    decode_logical_z_readout,
)
from src.simulations.physical.physical_coherence import (
    CoherenceEstimate,
    PauliEstimate,
    combine_pauli_estimates,
)


PAULI_BASES = ("X", "Y", "Z")

# ==========================================
# Logical Pauli (coherence) backend configuration
# ==========================================
# Selects the backend used by estimate_logical_pauli_basis/estimate_logical_coherence,
# independently of logical.py's SIMULATION_BACKEND (which only controls the Bell part).
COHERENCE_SIMULATION_BACKEND: str = "rust"  # "python", "rust", or "metal"


@dataclass(frozen=True)
class LogicalPauliEstimate:
    """One logical Pauli estimate after resource-state projection."""

    basis: str
    raw_attempts: int
    projection_accepted_count: int
    minus_count: int

    @property
    def mean(self) -> float:
        return 1.0 - (2.0 * self.minus_count / self.projection_accepted_count)

    @property
    def projection_pass_rate(self) -> float:
        return self.projection_accepted_count / self.raw_attempts


@dataclass(frozen=True)
class LogicalCoherenceEstimate:
    """Logical X/Y/Z statistics and their reconstructed coherent contribution."""

    x: LogicalPauliEstimate
    y: LogicalPauliEstimate
    z: LogicalPauliEstimate
    coherence: CoherenceEstimate

    @property
    def raw_copies_used(self) -> int:
        return self.x.raw_attempts + self.y.raw_attempts + self.z.raw_attempts

    @property
    def accepted_copies_used(self) -> int:
        return (
            self.x.projection_accepted_count
            + self.y.projection_accepted_count
            + self.z.projection_accepted_count
        )


def logical_pauli_support(distance: int, basis: str) -> dict[int, str]:
    """Return a local-qubit Pauli string representing logical X, Y, or Z."""
    if distance <= 0:
        raise ValueError("distance must be positive.")
    normalized_basis = basis.upper()
    if normalized_basis not in PAULI_BASES:
        raise ValueError(f"basis must be one of {PAULI_BASES}.")

    logical_x_path = range(0, distance**2, distance)
    logical_z_path = range(distance)
    if normalized_basis == "X":
        return {qubit: "X" for qubit in logical_x_path}
    if normalized_basis == "Z":
        return {qubit: "Z" for qubit in logical_z_path}

    support = {qubit: "X" for qubit in logical_x_path}
    for qubit in logical_z_path:
        support[qubit] = "Y" if qubit in support else "Z"
    return support


def measure_logical_pauli_parity(
    patch: SurfaceCode,
    state: QuantumState,
    basis: str,
    *,
    reg_offset: int = 0,
    qubit_offset: int = 0,
    readout_error_rate: float = 0.0,
) -> int:
    """Destructively measure a logical Pauli and return its noisy minus bit.

    The X and Z branches measure every data qubit and decode the resulting
    stabilizer syndrome.  The Y branch retains the direct mixed-basis Pauli
    string measurement because that record does not determine a surface-code
    syndrome.
    """
    normalized_basis = basis.upper()
    support = logical_pauli_support(patch.d, normalized_basis)
    circuit = QuantumCircuit(state.get_qubit_count())
    measurement_support = (
        {local_qubit: normalized_basis for local_qubit in range(patch.d**2)}
        if normalized_basis in {"X", "Z"}
        else support
    )
    for register_delta, (local_qubit, pauli) in enumerate(measurement_support.items()):
        global_qubit = qubit_offset + local_qubit
        if pauli == "X":
            circuit.add_H_gate(global_qubit)
        elif pauli == "Y":
            circuit.add_Sdag_gate(global_qubit)
            circuit.add_H_gate(global_qubit)
        circuit.add_gate(Measurement(global_qubit, reg_offset + register_delta))
    circuit.update_quantum_state(state)
    outcomes = [
        state.get_classical_value(reg_offset + register_delta)
        ^ int(np.random.random() < readout_error_rate)
        for register_delta in range(len(measurement_support))
    ]
    if normalized_basis == "X":
        return decode_logical_x_readout(patch, outcomes)
    if normalized_basis == "Z":
        return decode_logical_z_readout(patch, outcomes)
    return sum(outcomes) % 2


def combine_logical_pauli_estimates(
    x: LogicalPauliEstimate,
    y: LogicalPauliEstimate,
    z: LogicalPauliEstimate,
    theta: float,
) -> LogicalCoherenceEstimate:
    """Reconstruct logical |c|^2 from projected logical Pauli statistics."""
    for expected_basis, estimate in zip(PAULI_BASES, (x, y, z), strict=True):
        if estimate.basis != expected_basis:
            raise ValueError(f"expected {expected_basis} estimate, got {estimate.basis}.")
        if estimate.projection_accepted_count < 2:
            raise ValueError("each logical Pauli basis requires at least two accepted shots.")

    coherence = combine_pauli_estimates(
        PauliEstimate("X", x.projection_accepted_count, x.minus_count),
        PauliEstimate("Y", y.projection_accepted_count, y.minus_count),
        PauliEstimate("Z", z.projection_accepted_count, z.minus_count),
        theta,
    )
    return LogicalCoherenceEstimate(x=x, y=y, z=z, coherence=coherence)
