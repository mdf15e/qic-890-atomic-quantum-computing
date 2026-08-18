from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from qulacs import QuantumState

from src.models.surface_code import MultiPatchSurfaceCode
from src.simulations.physical.physical_bell import BellEstimate


@dataclass(frozen=True)
class LogicalBellOutcome:
    """Final logical Bell-readout outcome for one accepted state pair."""

    target_z_postselected: bool
    control_x_minus_bit: int


@dataclass(frozen=True)
class LogicalBellEstimate:
    """Logical Bell statistics conditioned on successful code-space projection."""

    bell: BellEstimate
    raw_attempts: int
    projection_accepted_count: int
    target_z_postselected_count: int

    @property
    def d_hat(self) -> float:
        return self.bell.d_hat

    @property
    def raw_copies_used(self) -> int:
        return 2 * self.raw_attempts

    @property
    def projection_pass_rate(self) -> float:
        return self.projection_accepted_count / self.raw_attempts

    @property
    def target_z_rate_given_projection(self) -> float:
        return self.target_z_postselected_count / self.projection_accepted_count


def measure_logical_bell_outcome(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    *,
    postselect_target_z_bit: int = 1,
    target_register_offset: int = 0,
    control_register_offset: int = 64,
    readout_error_rate: float = 0.0,
) -> LogicalBellOutcome:
    """Measure target logical Z and, on the selected branch, control logical X."""
    if postselect_target_z_bit not in (0, 1):
        raise ValueError("postselect_target_z_bit must be 0 or 1.")
    if not 0.0 <= readout_error_rate <= 1.0:
        raise ValueError("readout_error_rate must satisfy 0 <= value <= 1.")

    target_patch = multi.patch(1)
    target_z_parity = target_patch.measure_logical_z_parity_destructive(
        state,
        reg_offset=target_register_offset,
        qubit_offset=multi.patch_offset(1),
    )
    if readout_error_rate > 0.0:
        target_z_parity = _apply_physical_readout_flips_to_parity(
            target_z_parity,
            path_weight=target_patch.d,
            readout_error_rate=readout_error_rate,
        )
    target_z_postselected = target_z_parity == postselect_target_z_bit
    if not target_z_postselected:
        return LogicalBellOutcome(False, 0)

    control_patch = multi.patch(0)
    control_x_minus_bit = control_patch.measure_logical_x_parity_destructive(
        state,
        reg_offset=control_register_offset,
        qubit_offset=multi.patch_offset(0),
    )
    if readout_error_rate > 0.0:
        control_x_minus_bit = _apply_physical_readout_flips_to_parity(
            control_x_minus_bit,
            path_weight=control_patch.d,
            readout_error_rate=readout_error_rate,
        )
    return LogicalBellOutcome(True, control_x_minus_bit)


def _apply_physical_readout_flips_to_parity(
    parity_bit: int,
    *,
    path_weight: int,
    readout_error_rate: float,
) -> int:
    """Apply independent physical readout flips to a measured logical-string parity."""
    if path_weight <= 0:
        raise ValueError("path_weight must be positive.")
    if readout_error_rate == 0.0:
        return parity_bit
    readout_flip_parity = int(np.count_nonzero(np.random.random(path_weight) < readout_error_rate))
    return parity_bit ^ (readout_flip_parity % 2)


def logical_bell_estimate_from_counts(
    *,
    raw_attempts: int,
    projection_accepted_count: int,
    target_z_postselected_count: int,
    singlet_count: int,
) -> LogicalBellEstimate:
    """Build the projected logical singlet estimate from aggregate protocol counts."""
    if raw_attempts <= 0:
        raise ValueError("raw_attempts must be positive.")
    if not 0 < projection_accepted_count <= raw_attempts:
        raise ValueError("projection_accepted_count must be between 1 and raw_attempts.")
    if not 0 <= singlet_count <= target_z_postselected_count <= projection_accepted_count:
        raise ValueError("logical Bell counts are inconsistent.")

    return LogicalBellEstimate(
        bell=BellEstimate(
            shots=projection_accepted_count,
            singlet_count=singlet_count,
        ),
        raw_attempts=raw_attempts,
        projection_accepted_count=projection_accepted_count,
        target_z_postselected_count=target_z_postselected_count,
    )
