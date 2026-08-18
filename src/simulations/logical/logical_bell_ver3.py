from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import Measurement

from src.models.surface_code import MultiPatchSurfaceCode, SurfaceCode
from src.simulations.physical.physical_bell import BellEstimate


@dataclass(frozen=True)
class LogicalBellVer3Outcome:
    """Decoded terminal measurements from the transversal-CNOT Bell analyzer."""

    target_z_minus_bit: int
    control_x_minus_bit: int | None

    @property
    def target_z_postselected(self) -> bool:
        """Return whether the decoded target measurement selected the minus branch."""
        return self.target_z_minus_bit == 1

    @property
    def singlet_detected(self) -> bool:
        """Return whether both decoded logical measurements identify the singlet."""
        return self.target_z_minus_bit == 1 and self.control_x_minus_bit == 1


@dataclass(frozen=True)
class LogicalBellEstimate:
    """Logical Bell statistics conditioned on successful code-space projection."""

    bell: BellEstimate
    raw_attempts: int
    projection_accepted_count: int
    target_z_postselected_count: int

    @property
    def d_hat(self) -> float:
        """Return the decoded logical singlet frequency."""
        return self.bell.d_hat

    @property
    def raw_copies_used(self) -> int:
        """Return two resource copies for every attempted Bell measurement."""
        return 2 * self.raw_attempts

    @property
    def projection_pass_rate(self) -> float:
        """Return the fraction of pairs accepted by resource-state projection."""
        return self.projection_accepted_count / self.raw_attempts

    @property
    def target_z_rate_given_projection(self) -> float:
        """Return the decoded target-Z minus rate after state projection."""
        return self.target_z_postselected_count / self.projection_accepted_count


def _measure_all_data_with_readout_error(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    patch_idx: int,
    *,
    basis: Literal["X", "Z"],
    readout_error_rate: float,
    reg_offset: int,
) -> list[int]:
    """Measure every data qubit and apply independent flips to the recorded bits."""
    if not 0 <= patch_idx < multi.n_patches:
        raise ValueError("patch_idx is outside the available patch range.")
    if not 0.0 <= readout_error_rate <= 1.0:
        raise ValueError("readout_error_rate must satisfy 0 <= value <= 1.")

    qubit_offset = multi.patch_offset(patch_idx)
    circuit = QuantumCircuit(multi.n_qubit())
    for local_qubit in range(multi.d**2):
        global_qubit = qubit_offset + local_qubit
        if basis == "X":
            circuit.add_H_gate(global_qubit)
        circuit.add_gate(Measurement(global_qubit, reg_offset + local_qubit))
    circuit.update_quantum_state(state)

    outcomes = np.fromiter(
        (state.get_classical_value(reg_offset + local_qubit) for local_qubit in range(multi.d**2)),
        dtype=np.uint8,
        count=multi.d**2,
    )
    if readout_error_rate > 0.0:
        outcomes ^= (np.random.random(multi.d**2) < readout_error_rate).astype(np.uint8)
    return [int(outcome) for outcome in outcomes]


def _syndrome_from_outcomes(
    outcomes: list[int],
    stabilizer_supports: list[list[int]],
) -> dict[tuple[int, ...], int]:
    """Calculate every stabilizer parity from one destructive readout record."""
    return {
        tuple(support): sum(outcomes[local_qubit] for local_qubit in support) % 2
        for support in stabilizer_supports
    }


def measure_logical_z_destructive_decoded(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    patch_idx: int,
    *,
    readout_error_rate: float,
    reg_offset: int = 0,
) -> int:
    """Decode logical Z from all physical Z-readout outcomes of one patch."""
    patch = multi.patch(patch_idx)
    outcomes = _measure_all_data_with_readout_error(
        multi,
        state,
        patch_idx,
        basis="Z",
        readout_error_rate=readout_error_rate,
        reg_offset=reg_offset,
    )
    return decode_logical_z_readout(patch, outcomes)


def measure_logical_x_destructive_decoded(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    patch_idx: int,
    *,
    readout_error_rate: float,
    reg_offset: int = 64,
) -> int:
    """Decode logical X from all physical X-readout outcomes of one patch."""
    patch = multi.patch(patch_idx)
    outcomes = _measure_all_data_with_readout_error(
        multi,
        state,
        patch_idx,
        basis="X",
        readout_error_rate=readout_error_rate,
        reg_offset=reg_offset,
    )
    return decode_logical_x_readout(patch, outcomes)


def measure_logical_bell_ver3_after_cnot(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    *,
    readout_error_rate: float,
    target_register_offset: int = 0,
    control_register_offset: int = 64,
) -> LogicalBellVer3Outcome:
    """Decode target Z first and measure control X only on its minus branch."""
    if multi.n_patches < 2:
        raise ValueError("logical Bell measurement requires at least two patches.")

    target_z_minus_bit = measure_logical_z_destructive_decoded(
        multi,
        state,
        patch_idx=1,
        readout_error_rate=readout_error_rate,
        reg_offset=target_register_offset,
    )
    if target_z_minus_bit == 0:
        return LogicalBellVer3Outcome(
            target_z_minus_bit=0,
            control_x_minus_bit=None,
        )

    control_x_minus_bit = measure_logical_x_destructive_decoded(
        multi,
        state,
        patch_idx=0,
        readout_error_rate=readout_error_rate,
        reg_offset=control_register_offset,
    )
    return LogicalBellVer3Outcome(
        target_z_minus_bit=1,
        control_x_minus_bit=control_x_minus_bit,
    )


def apply_transversal_cnot_and_measure_logical_bell_ver3(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    *,
    operation_error_rate: float,
    readout_error_rate: float,
) -> LogicalBellVer3Outcome:
    """Apply transversal CNOT and perform the decoded terminal Bell readout."""
    if not 0.0 <= operation_error_rate <= 1.0:
        raise ValueError("operation_error_rate must satisfy 0 <= value <= 1.")
    multi.apply_transversal_CNOT(
        state,
        control_patch=0,
        target_patch=1,
        p=operation_error_rate,
    )
    return measure_logical_bell_ver3_after_cnot(
        multi,
        state,
        readout_error_rate=readout_error_rate,
    )


def logical_bell_estimate_from_counts(
    *,
    raw_attempts: int,
    projection_accepted_count: int,
    target_z_postselected_count: int,
    singlet_count: int,
) -> LogicalBellEstimate:
    """Build the decoded logical singlet estimate from aggregate counts."""
    if raw_attempts <= 0:
        raise ValueError("raw_attempts must be positive.")
    if not 0 < projection_accepted_count <= raw_attempts:
        raise ValueError("projection_accepted_count must be between 1 and raw_attempts.")
    if not 0 <= singlet_count <= target_z_postselected_count <= projection_accepted_count:
        raise ValueError("logical Bell counts are inconsistent.")
    return LogicalBellEstimate(
        bell=BellEstimate(shots=projection_accepted_count, singlet_count=singlet_count),
        raw_attempts=raw_attempts,
        projection_accepted_count=projection_accepted_count,
        target_z_postselected_count=target_z_postselected_count,
    )


def decode_logical_z_readout(patch: SurfaceCode, outcomes: list[int]) -> int:
    """Decode logical Z from a complete physical Z-readout record."""
    if len(outcomes) != patch.d**2 or any(bit not in (0, 1) for bit in outcomes):
        raise ValueError("outcomes must contain one binary value per data qubit.")
    syndrome = _syndrome_from_outcomes(outcomes, patch._get_As_position())
    raw_logical_bit = sum(outcomes[local_qubit] for local_qubit in range(patch.d)) % 2
    return raw_logical_bit ^ patch.decode_x_error(syndrome)


def decode_logical_x_readout(patch: SurfaceCode, outcomes: list[int]) -> int:
    """Decode logical X from a complete physical X-readout record."""
    if len(outcomes) != patch.d**2 or any(bit not in (0, 1) for bit in outcomes):
        raise ValueError("outcomes must contain one binary value per data qubit.")
    syndrome = _syndrome_from_outcomes(outcomes, patch._get_Bp_position())
    raw_logical_bit = (
        sum(outcomes[local_qubit] for local_qubit in range(0, patch.d**2, patch.d)) % 2
    )
    return raw_logical_bit ^ patch.decode_z_error(syndrome)
