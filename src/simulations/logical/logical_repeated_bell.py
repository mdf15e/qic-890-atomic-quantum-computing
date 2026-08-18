from __future__ import annotations

import argparse
import secrets
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import DepolarizingNoise, Measurement, TwoQubitDepolarizingNoise, X

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from src.models.surface_code import MultiPatchSurfaceCode
from src.simulations.logical.logical import (
    BELL_SHOTS,
    COHERENCE_SIMULATION_BACKEND,
    DISTANCE,
    OPERATION_ERROR_RATES,
    PAULI_SHOTS_PER_BASIS,
    PERTURBED_POSITION,
    RESOURCE_ERROR_RATE,
    RUST_RANDOM_SEED,
    RUST_WORKER_THREADS,
    TimeScheduleState,
    _apply_parallel_rotation_time_step,
    _build_logical_path_z_noise_circuit,
    _build_logical_rotation_circuit,
    _project_patch_to_code_space,
    _save_multi_rate_sweep_plot,
    _timestamped_logical_output_dir,
    _target_theta_to_physical_alpha,
    _theory_true_bell_d,
    _theory_true_coherence_squared,
    _theory_true_fidelity,
    estimate_logical_coherence,
    estimate_logical_state_tomography,
)
from src.simulations.logical.logical_coherence import PAULI_BASES, LogicalCoherenceEstimate
from src.simulations.logical.logical_pauli_frame import PauliFrame
from src.simulations.logical.logical_rust import (
    run_metal_repeated_bell_chunk,
    run_rust_repeated_bell_chunk,
)
from src.simulations.logical.logical_spacetime_decoder import decode_syndrome_history
from src.simulations.logical.logical_state_tomography import STATE_TOMOGRAPHY_BACKEND
from src.simulations.logging_utils import tee_stdout_to_file
from src.simulations.physical.physical import (
    PhysicalFidelityEstimate,
    combine_physical_fidelity_estimates,
    estimate_bell_d_standard_error,
    estimate_coherence_squared_standard_error,
    estimate_infidelity_standard_error,
)
from src.simulations.physical.physical_bell import BellEstimate


# ==========================================
# Repeated logical Bell simulation configuration
# ==========================================
THETA_OVER_PI_VALUES: list[float] = [0.01, 0.02, 0.03, 0.04, 0.05]
REPEATED_RESOURCE_ERROR_RATE: float = RESOURCE_ERROR_RATE
REPEATED_OPERATION_ERROR_RATES: list[float] = list(OPERATION_ERROR_RATES)
REPEATED_BELL_SHOTS: int = BELL_SHOTS
REPEATED_PAULI_SHOTS_PER_BASIS: int = PAULI_SHOTS_PER_BASIS
REPEATED_BELL_PARITY_ROUNDS: int = 3
# Set this to True to run decoded QEC cycles before every Bell-parity measurement.
REPEATED_BELL_USE_QEC: bool = False
REPEATED_BELL_QEC_CYCLES_WHEN_ENABLED: int = DISTANCE
REPEATED_BELL_QEC_CYCLES_PER_PARITY: int = (
    REPEATED_BELL_QEC_CYCLES_WHEN_ENABLED if REPEATED_BELL_USE_QEC else 0
)
REPEATED_BELL_BACKEND: str = "metal"
REPEATED_COHERENCE_BACKEND: str = COHERENCE_SIMULATION_BACKEND
REPEATED_TOMOGRAPHY_BACKEND: str = STATE_TOMOGRAPHY_BACKEND
REPEATED_RUST_WORKER_THREADS: int = RUST_WORKER_THREADS
REPEATED_METAL_BATCH_SIZE: int = 4


@dataclass(frozen=True)
class RepeatedBellMeasurementOutcome:
    """Repeated logical Bell-parity result after measurement-error detection."""

    accepted: bool
    xx_minus_bit: int
    zz_minus_bit: int

    @property
    def singlet_detected(self) -> bool:
        """Return whether the accepted Bell parities identify the singlet branch."""
        return self.accepted and self.xx_minus_bit == 1 and self.zz_minus_bit == 1


@dataclass(frozen=True)
class RepeatedLogicalBellEstimate:
    """Logical Bell estimate using repeated parity measurements with rejection."""

    bell: BellEstimate
    raw_attempts: int
    projection_accepted_count: int
    bell_measurement_accepted_count: int

    @property
    def d_hat(self) -> float:
        """Return the accepted repeated-Bell singlet frequency."""
        return self.bell.d_hat

    @property
    def raw_copies_used(self) -> int:
        """Return the number of consumed resource-state copies before postselection."""
        return 2 * self.raw_attempts

    @property
    def projection_pass_rate(self) -> float:
        """Return the fraction of raw attempts whose two patches passed projection."""
        return self.projection_accepted_count / self.raw_attempts

    @property
    def bell_measurement_acceptance_rate_given_projection(self) -> float:
        """Return the repeated Bell-measurement acceptance rate after projection."""
        return self.bell_measurement_accepted_count / self.projection_accepted_count


@dataclass(frozen=True)
class RepeatedLogicalFidelityEstimate:
    """Combined fidelity estimate using repeated logical Bell parity data."""

    bell: RepeatedLogicalBellEstimate
    coherence: LogicalCoherenceEstimate
    fidelity: PhysicalFidelityEstimate

    @property
    def raw_copies_used(self) -> int:
        """Return raw resource copies used by Bell and coherence components."""
        return self.bell.raw_copies_used + self.coherence.raw_copies_used

    @property
    def accepted_copies_used(self) -> int:
        """Return accepted resource copies used by Bell and coherence components."""
        return (2 * self.bell.bell_measurement_accepted_count) + (
            self.coherence.accepted_copies_used
        )


@dataclass(frozen=True)
class RepeatedLogicalFidelitySweepResult:
    """Repeated logical Bell/coherence/fidelity sweep results for one operation rate."""

    theta_over_pi: np.ndarray
    bell_d_hat: np.ndarray
    bell_d_standard_errors: np.ndarray
    bell_projection_pass_rates: np.ndarray
    repeated_bell_acceptance_rates: np.ndarray
    bell_d_theory: np.ndarray
    coherence_c_squared_hat: np.ndarray
    coherence_c_squared_standard_errors: np.ndarray
    coherence_c_squared_theory: np.ndarray
    estimated_infidelities: np.ndarray
    infidelity_standard_errors: np.ndarray
    true_infidelities: np.ndarray
    tomography_estimated_infidelities: np.ndarray
    tomography_infidelity_standard_errors: np.ndarray


def _logical_x_path_global(multi: MultiPatchSurfaceCode, patch_idx: int) -> list[int]:
    """Return the global data-qubit support of one patch logical X representative."""
    offset = multi.patch_offset(patch_idx)
    return [offset + local_idx for local_idx in range(0, multi.d**2, multi.d)]


def _logical_z_path_global(multi: MultiPatchSurfaceCode, patch_idx: int) -> list[int]:
    """Return the global data-qubit support of one patch logical Z representative."""
    offset = multi.patch_offset(patch_idx)
    return [offset + local_idx for local_idx in range(multi.d)]


def _add_noisy_cnot(
    circuit: QuantumCircuit,
    control: int,
    target: int,
    operation_error_rate: float,
) -> None:
    """Append one CNOT followed by the configured two-qubit depolarizing noise."""
    circuit.add_CNOT_gate(control, target)
    if operation_error_rate > 0.0:
        circuit.add_gate(TwoQubitDepolarizingNoise(control, target, operation_error_rate))


def _apply_syndrome_readout_errors(
    measured_syndrome: dict[tuple[int, ...], int],
    readout_error_rate: float,
) -> dict[tuple[int, ...], int]:
    """Flip each stabilizer readout independently with the configured probability."""
    if readout_error_rate <= 0.0:
        return measured_syndrome
    return {
        stabilizer: int(bit) ^ int(np.random.random() < readout_error_rate)
        for stabilizer, bit in measured_syndrome.items()
    }


def update_pauli_frame_from_spacetime_qec(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    frame: PauliFrame,
    *,
    qec_cycles: int,
    operation_error_rate: float,
) -> None:
    """Decode repeated stabilizer measurements jointly and update the Pauli frame."""
    if qec_cycles <= 0:
        raise ValueError("qec_cycles must be positive.")
    if not 0.0 <= operation_error_rate <= 1.0:
        raise ValueError("operation_error_rate must satisfy 0 <= value <= 1.")
    frame.validate_shape(n_patches=multi.n_patches, data_qubits_per_patch=multi.d**2)

    as_supports = tuple(tuple(support) for support in multi.patch(0)._get_As_position())
    bp_supports = tuple(tuple(support) for support in multi.patch(0)._get_Bp_position())
    as_histories = np.empty(
        (multi.n_patches, qec_cycles, len(as_supports)),
        dtype=np.uint8,
    )
    bp_histories = np.empty(
        (multi.n_patches, qec_cycles, len(bp_supports)),
        dtype=np.uint8,
    )
    frame_as = [frame.syndrome(index, "X", as_supports) for index in range(multi.n_patches)]
    frame_bp = [frame.syndrome(index, "Z", bp_supports) for index in range(multi.n_patches)]

    for round_index in range(qec_cycles):
        for patch_idx in range(multi.n_patches):
            patch = multi.patch(patch_idx)
            ancilla_idx = multi.ancilla_index(patch_idx)
            offset = multi.patch_offset(patch_idx)
            measured_as = _apply_syndrome_readout_errors(
                patch.measure_stabilizers(
                    state,
                    stabs_type="As",
                    ancilla_idx=ancilla_idx,
                    reg_offset=0,
                    p=operation_error_rate,
                    qubit_offset=offset,
                    circuit_n_qubit=multi.n_qubit(),
                ),
                operation_error_rate,
            )
            measured_bp = _apply_syndrome_readout_errors(
                patch.measure_stabilizers(
                    state,
                    stabs_type="Bp",
                    ancilla_idx=ancilla_idx,
                    reg_offset=len(measured_as),
                    p=operation_error_rate,
                    qubit_offset=offset,
                    circuit_n_qubit=multi.n_qubit(),
                ),
                operation_error_rate,
            )
            as_histories[patch_idx, round_index] = (
                np.fromiter(
                    measured_as.values(),
                    dtype=np.uint8,
                )
                ^ frame_as[patch_idx]
            )
            bp_histories[patch_idx, round_index] = (
                np.fromiter(
                    measured_bp.values(),
                    dtype=np.uint8,
                )
                ^ frame_bp[patch_idx]
            )

    for patch_idx in range(multi.n_patches):
        x_result = decode_syndrome_history(
            as_histories[patch_idx],
            as_supports,
            n_data_qubits=multi.d**2,
            data_error_probability=operation_error_rate,
            measurement_error_probability=operation_error_rate,
        )
        z_result = decode_syndrome_history(
            bp_histories[patch_idx],
            bp_supports,
            n_data_qubits=multi.d**2,
            data_error_probability=operation_error_rate,
            measurement_error_probability=operation_error_rate,
        )
        frame.compose_recovery(patch_idx, "X", x_result.final_recovery)
        frame.compose_recovery(patch_idx, "Z", z_result.final_recovery)


def measure_logical_two_patch_parity_once(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    basis: str,
    *,
    operation_error_rate: float = 0.0,
    reg_idx: int = 512,
    pauli_frame: PauliFrame | None = None,
) -> int:
    """Measure logical X_L X_L or Z_L Z_L once using an ancilla parity circuit.

    Returns a parity bit: 0 for eigenvalue +1, and 1 for eigenvalue -1.
    """
    normalized_basis = basis.upper()
    if normalized_basis not in {"X", "Z"}:
        raise ValueError("basis must be 'X' or 'Z'.")
    if multi.n_patches < 2:
        raise ValueError("two-patch parity measurement requires at least two patches.")

    ancilla_idx = multi.ancilla_index(0)
    circuit = QuantumCircuit(multi.n_qubit())
    if normalized_basis == "X":
        circuit.add_H_gate(ancilla_idx)
        for patch_idx in (0, 1):
            for data_idx in _logical_x_path_global(multi, patch_idx):
                _add_noisy_cnot(circuit, ancilla_idx, data_idx, operation_error_rate)
        circuit.add_H_gate(ancilla_idx)
    else:
        for patch_idx in (0, 1):
            for data_idx in _logical_z_path_global(multi, patch_idx):
                _add_noisy_cnot(circuit, data_idx, ancilla_idx, operation_error_rate)
    circuit.add_gate(Measurement(ancilla_idx, reg_idx))
    circuit.update_quantum_state(state)

    parity_bit = state.get_classical_value(reg_idx)
    if parity_bit == 1:
        X(ancilla_idx).update_quantum_state(state)
    if operation_error_rate > 0.0 and np.random.random() < operation_error_rate:
        parity_bit ^= 1
    if pauli_frame is not None:
        logical_support = (
            range(0, multi.d**2, multi.d) if normalized_basis == "X" else range(multi.d)
        )
        parity_bit ^= pauli_frame.two_patch_parity_flip(
            measured_pauli=normalized_basis,
            logical_support=logical_support,
        )
    return parity_bit


def _consistent_repeated_bit(bits: list[int]) -> int | None:
    """Return the repeated bit if all rounds agree; otherwise return None."""
    if not bits:
        raise ValueError("at least one repeated parity round is required.")
    first = bits[0]
    return first if all(bit == first for bit in bits) else None


def measure_repeated_logical_bell_parities(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    *,
    parity_rounds: int = REPEATED_BELL_PARITY_ROUNDS,
    qec_cycles_per_parity: int = REPEATED_BELL_QEC_CYCLES_PER_PARITY,
    operation_error_rate: float = 0.0,
    reg_offset: int = 512,
) -> RepeatedBellMeasurementOutcome:
    """Alternate frame-based QEC with repeated logical Bell-parity measurements."""
    if parity_rounds <= 0:
        raise ValueError("parity_rounds must be positive.")
    if qec_cycles_per_parity < 0:
        raise ValueError("qec_cycles_per_parity must be non-negative.")

    pauli_frame = PauliFrame.zero(
        n_patches=multi.n_patches,
        data_qubits_per_patch=multi.d**2,
    )
    xx_history: list[int] = []
    for round_idx in range(parity_rounds):
        if qec_cycles_per_parity > 0:
            update_pauli_frame_from_spacetime_qec(
                multi,
                state,
                pauli_frame,
                qec_cycles=qec_cycles_per_parity,
                operation_error_rate=operation_error_rate,
            )
        xx_history.append(
            measure_logical_two_patch_parity_once(
                multi,
                state,
                "X",
                operation_error_rate=operation_error_rate,
                reg_idx=reg_offset + round_idx,
                pauli_frame=pauli_frame,
            )
        )
    xx_bit = _consistent_repeated_bit(xx_history)
    if xx_bit is None:
        return RepeatedBellMeasurementOutcome(False, 0, 0)

    zz_history: list[int] = []
    for round_idx in range(parity_rounds):
        if qec_cycles_per_parity > 0:
            update_pauli_frame_from_spacetime_qec(
                multi,
                state,
                pauli_frame,
                qec_cycles=qec_cycles_per_parity,
                operation_error_rate=operation_error_rate,
            )
        zz_history.append(
            measure_logical_two_patch_parity_once(
                multi,
                state,
                "Z",
                operation_error_rate=operation_error_rate,
                reg_idx=reg_offset + parity_rounds + round_idx,
                pauli_frame=pauli_frame,
            )
        )
    zz_bit = _consistent_repeated_bit(zz_history)
    if zz_bit is None:
        return RepeatedBellMeasurementOutcome(False, 0, 0)

    return RepeatedBellMeasurementOutcome(True, xx_bit, zz_bit)


def repeated_logical_bell_estimate_from_counts(
    *,
    raw_attempts: int,
    projection_accepted_count: int,
    bell_measurement_accepted_count: int,
    singlet_count: int,
) -> RepeatedLogicalBellEstimate:
    """Build a repeated logical Bell estimate from aggregate accepted counts."""
    if raw_attempts <= 0:
        raise ValueError("raw_attempts must be positive.")
    if not 0 < projection_accepted_count <= raw_attempts:
        raise ValueError("projection_accepted_count must be between 1 and raw_attempts.")
    if not 0 < bell_measurement_accepted_count <= projection_accepted_count:
        raise ValueError(
            "bell_measurement_accepted_count must be between 1 and projection_accepted_count."
        )
    if not 0 <= singlet_count <= bell_measurement_accepted_count:
        raise ValueError("repeated Bell counts are inconsistent.")

    return RepeatedLogicalBellEstimate(
        bell=BellEstimate(
            shots=bell_measurement_accepted_count,
            singlet_count=singlet_count,
        ),
        raw_attempts=raw_attempts,
        projection_accepted_count=projection_accepted_count,
        bell_measurement_accepted_count=bell_measurement_accepted_count,
    )


def _prepare_two_rotated_resource_patches(
    theta: float,
    resource_error_rate: float,
) -> tuple[
    MultiPatchSurfaceCode,
    QuantumState,
    QuantumCircuit,
    QuantumCircuit,
    set[int],
    QuantumCircuit | None,
]:
    """Build reusable objects for two logical resource-state preparation circuits."""
    alpha = _target_theta_to_physical_alpha(theta, path_length=DISTANCE)
    multi = MultiPatchSurfaceCode(d=DISTANCE, noise_model=DepolarizingNoise, n_patches=2)
    prepared_state = QuantumState(multi.n_qubit())
    prepared_state.set_zero_state()
    for patch_idx in (0, 1):
        patch = multi.patch(patch_idx)
        patch.prepare_logical_plus_by_circuit(
            prepared_state,
            p=0.0,
            qubit_offset=multi.patch_offset(patch_idx),
            circuit_n_qubit=multi.n_qubit(),
        )

    rotation_circuit_control, active_control = _build_logical_rotation_circuit(
        multi, patch_idx=0, alpha=alpha
    )
    rotation_circuit_target, active_target = _build_logical_rotation_circuit(
        multi, patch_idx=1, alpha=alpha
    )
    rotation_active_qubits = active_control | active_target
    logical_path_z_noise_circuit = None
    if PERTURBED_POSITION == "logical_path":
        logical_path_z_noise_circuit = _build_logical_path_z_noise_circuit(
            multi=multi,
            path_qubits=rotation_active_qubits,
            z_error_rate=resource_error_rate / 3.0,
        )
    return (
        multi,
        prepared_state,
        rotation_circuit_control,
        rotation_circuit_target,
        rotation_active_qubits,
        logical_path_z_noise_circuit,
    )


def estimate_repeated_logical_bell(
    *,
    theta: float,
    resource_error_rate: float = REPEATED_RESOURCE_ERROR_RATE,
    raw_attempts: int = REPEATED_BELL_SHOTS,
    operation_error_rate: float = 0.0,
    parity_rounds: int = REPEATED_BELL_PARITY_ROUNDS,
    qec_cycles_per_parity: int = REPEATED_BELL_QEC_CYCLES_PER_PARITY,
    seed: int | None = RUST_RANDOM_SEED,
    backend: str = REPEATED_BELL_BACKEND,
    threads: int = REPEATED_RUST_WORKER_THREADS,
    metal_batch_size: int = REPEATED_METAL_BATCH_SIZE,
) -> RepeatedLogicalBellEstimate:
    """Estimate the logical singlet probability with repeated Bell-parity detection."""
    if raw_attempts <= 0:
        raise ValueError("raw_attempts must be positive.")
    if parity_rounds <= 0:
        raise ValueError("parity_rounds must be positive.")
    if qec_cycles_per_parity < 0:
        raise ValueError("qec_cycles_per_parity must be non-negative.")
    if metal_batch_size <= 0:
        raise ValueError("metal_batch_size must be positive.")
    if backend in {"rust", "metal"}:
        if DISTANCE != 3:
            raise ValueError("Fast repeated Bell backends currently support DISTANCE=3 only.")
        alpha = _target_theta_to_physical_alpha(theta, path_length=DISTANCE)
        rust_seed = secrets.randbits(64) if seed is None else seed
        chunk_runner = (
            run_rust_repeated_bell_chunk if backend == "rust" else run_metal_repeated_bell_chunk
        )
        chunk_arguments: dict[str, Any] = dict(
            alpha=alpha,
            resource_error_rate=resource_error_rate,
            operation_error_rate=operation_error_rate,
            shots=raw_attempts,
            seed=rust_seed,
            threads=threads,
            parity_rounds=parity_rounds,
            qec_cycles_per_parity=qec_cycles_per_parity,
        )
        if backend == "metal":
            chunk_arguments["batch_size"] = metal_batch_size
        (
            projection_accepted_count,
            bell_measurement_accepted_count,
            singlet_count,
        ) = chunk_runner(**chunk_arguments)
        if projection_accepted_count == 0:
            raise RuntimeError("no logical resource-state pairs passed code-space projection.")
        if bell_measurement_accepted_count == 0:
            raise RuntimeError("no repeated Bell measurements passed parity-history detection.")
        return repeated_logical_bell_estimate_from_counts(
            raw_attempts=raw_attempts,
            projection_accepted_count=projection_accepted_count,
            bell_measurement_accepted_count=bell_measurement_accepted_count,
            singlet_count=singlet_count,
        )
    if backend != "python":
        raise ValueError("backend must be 'python', 'rust', or 'metal'.")
    if seed is not None:
        np.random.seed(seed)

    (
        multi,
        prepared_state,
        rotation_circuit_control,
        rotation_circuit_target,
        rotation_active_qubits,
        logical_path_z_noise_circuit,
    ) = _prepare_two_rotated_resource_patches(theta, resource_error_rate)

    projection_accepted_count = 0
    bell_measurement_accepted_count = 0
    singlet_count = 0
    state = QuantumState(multi.n_qubit())

    for _ in range(raw_attempts):
        state.load(prepared_state)
        schedule = TimeScheduleState()
        _apply_parallel_rotation_time_step(
            multi=multi,
            state=state,
            rotation_circuits=[rotation_circuit_control, rotation_circuit_target],
            active_qubits=rotation_active_qubits,
            schedule=schedule,
            resource_error_rate=resource_error_rate,
            operation_error_rate=operation_error_rate,
            logical_path_z_noise_circuit=logical_path_z_noise_circuit,
        )
        projection_accepted = _project_patch_to_code_space(
            multi, state, patch_idx=0, projection_error_rate=operation_error_rate
        ) and _project_patch_to_code_space(
            multi, state, patch_idx=1, projection_error_rate=operation_error_rate
        )
        if not projection_accepted:
            continue
        projection_accepted_count += 1

        bell_outcome = measure_repeated_logical_bell_parities(
            multi,
            state,
            parity_rounds=parity_rounds,
            qec_cycles_per_parity=qec_cycles_per_parity,
            operation_error_rate=operation_error_rate,
        )
        if not bell_outcome.accepted:
            continue
        bell_measurement_accepted_count += 1
        if bell_outcome.singlet_detected:
            singlet_count += 1

    if projection_accepted_count == 0:
        raise RuntimeError("no logical resource-state pairs passed code-space projection.")
    if bell_measurement_accepted_count == 0:
        raise RuntimeError("no repeated Bell measurements passed parity-history detection.")

    return repeated_logical_bell_estimate_from_counts(
        raw_attempts=raw_attempts,
        projection_accepted_count=projection_accepted_count,
        bell_measurement_accepted_count=bell_measurement_accepted_count,
        singlet_count=singlet_count,
    )


def estimate_repeated_logical_fidelity(
    *,
    theta: float,
    resource_error_rate: float = REPEATED_RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = REPEATED_BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = REPEATED_PAULI_SHOTS_PER_BASIS,
    operation_error_rate: float = 0.0,
    parity_rounds: int = REPEATED_BELL_PARITY_ROUNDS,
    qec_cycles_per_parity: int = REPEATED_BELL_QEC_CYCLES_PER_PARITY,
    bell_backend: str = "python",
    bell_threads: int = REPEATED_RUST_WORKER_THREADS,
    metal_batch_size: int = REPEATED_METAL_BATCH_SIZE,
    coherence_backend: str = REPEATED_COHERENCE_BACKEND,
    bell_seed: int | None = RUST_RANDOM_SEED,
    coherence_seed: int | None = RUST_RANDOM_SEED,
    bias_correct_coherence: bool = True,
) -> RepeatedLogicalFidelityEstimate:
    """Combine repeated logical Bell data with the existing logical coherence estimator."""
    bell = estimate_repeated_logical_bell(
        theta=theta,
        resource_error_rate=resource_error_rate,
        raw_attempts=bell_raw_attempts,
        operation_error_rate=operation_error_rate,
        parity_rounds=parity_rounds,
        qec_cycles_per_parity=qec_cycles_per_parity,
        seed=bell_seed,
        backend=bell_backend,
        threads=bell_threads,
        metal_batch_size=metal_batch_size,
    )
    coherence = estimate_logical_coherence(
        theta=theta,
        resource_error_rate=resource_error_rate,
        raw_attempts_per_basis=pauli_raw_attempts_per_basis,
        operation_error_rate=operation_error_rate,
        backend=coherence_backend,
        seed=coherence_seed,
    )
    fidelity = combine_physical_fidelity_estimates(
        bell.bell,
        coherence.coherence,
        bias_correct_coherence=bias_correct_coherence,
    )
    return RepeatedLogicalFidelityEstimate(
        bell=bell,
        coherence=coherence,
        fidelity=fidelity,
    )


def run_repeated_logical_fidelity_sweep(
    theta_over_pi_values: Sequence[float] | np.ndarray,
    *,
    operation_error_rate: float,
    resource_error_rate: float = REPEATED_RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = REPEATED_BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = REPEATED_PAULI_SHOTS_PER_BASIS,
    parity_rounds: int = REPEATED_BELL_PARITY_ROUNDS,
    qec_cycles_per_parity: int = REPEATED_BELL_QEC_CYCLES_PER_PARITY,
    bell_backend: str = REPEATED_BELL_BACKEND,
    coherence_backend: str = REPEATED_COHERENCE_BACKEND,
    tomography_total_raw_copies: int | None = None,
    tomography_backend: str = REPEATED_TOMOGRAPHY_BACKEND,
    bell_threads: int = REPEATED_RUST_WORKER_THREADS,
    metal_batch_size: int = REPEATED_METAL_BATCH_SIZE,
    seed: int | None = RUST_RANDOM_SEED,
) -> RepeatedLogicalFidelitySweepResult:
    """Run repeated logical Bell fidelity estimation for one operation-error rate."""
    theta_axis = np.asarray(theta_over_pi_values, dtype=float)
    if theta_axis.size == 0:
        raise ValueError("theta_over_pi_values must contain at least one value.")

    bell_d_hat = np.empty(theta_axis.size)
    bell_d_standard_errors = np.empty(theta_axis.size)
    bell_projection_pass_rates = np.empty(theta_axis.size)
    repeated_bell_acceptance_rates = np.empty(theta_axis.size)
    bell_d_theory = np.empty(theta_axis.size)
    coherence_c_squared_hat = np.empty(theta_axis.size)
    coherence_c_squared_standard_errors = np.empty(theta_axis.size)
    coherence_c_squared_theory = np.empty(theta_axis.size)
    estimated_infidelities = np.empty(theta_axis.size)
    infidelity_standard_errors = np.empty(theta_axis.size)
    true_infidelities = np.empty(theta_axis.size)
    tomography_estimated_infidelities = np.empty(theta_axis.size)
    tomography_infidelity_standard_errors = np.empty(theta_axis.size)
    if tomography_total_raw_copies is None:
        tomography_total_raw_copies = (2 * bell_raw_attempts) + (
            len(PAULI_BASES) * pauli_raw_attempts_per_basis
        )

    sweep_seeds = (
        None
        if seed is None
        else np.random.SeedSequence(seed).generate_state(theta_axis.size, dtype=np.uint32)
    )

    print(
        f"=== repeated Bell operation noise p={operation_error_rate}: "
        f"starting {theta_axis.size} theta/pi points ==="
    )
    group_start = time.perf_counter()
    for index, theta_over_pi in enumerate(theta_axis):
        point_start = time.perf_counter()
        theta = float(theta_over_pi * np.pi)
        theta_seed = None if sweep_seeds is None else int(sweep_seeds[index])
        estimate = estimate_repeated_logical_fidelity(
            theta=theta,
            resource_error_rate=resource_error_rate,
            bell_raw_attempts=bell_raw_attempts,
            pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
            operation_error_rate=operation_error_rate,
            parity_rounds=parity_rounds,
            qec_cycles_per_parity=qec_cycles_per_parity,
            bell_backend=bell_backend,
            bell_threads=bell_threads,
            metal_batch_size=metal_batch_size,
            coherence_backend=coherence_backend,
            bell_seed=theta_seed,
            coherence_seed=theta_seed,
        )
        tomography_seed = (
            None
            if theta_seed is None
            else int(np.random.SeedSequence([theta_seed, 1]).generate_state(1)[0])
        )
        tomography = estimate_logical_state_tomography(
            theta=theta,
            resource_error_rate=resource_error_rate,
            total_raw_copies=tomography_total_raw_copies,
            operation_error_rate=operation_error_rate,
            backend=tomography_backend,
            seed=tomography_seed,
        )

        bell_d_hat[index] = estimate.bell.d_hat
        bell_d_standard_errors[index] = estimate_bell_d_standard_error(estimate.bell.bell)
        bell_projection_pass_rates[index] = estimate.bell.projection_pass_rate
        repeated_bell_acceptance_rates[index] = (
            estimate.bell.bell_measurement_acceptance_rate_given_projection
        )
        coherence_c_squared_hat[index] = (
            estimate.fidelity.coherence.coherence_squared_unbiased
            if estimate.fidelity.used_bias_correction
            else estimate.fidelity.coherence.coherence_squared_plugin
        )
        coherence_c_squared_standard_errors[index] = estimate_coherence_squared_standard_error(
            estimate.fidelity.coherence,
            theta,
            bias_correct_coherence=estimate.fidelity.used_bias_correction,
        )
        estimated_infidelities[index] = estimate.fidelity.infidelity_hat
        infidelity_standard_errors[index] = estimate_infidelity_standard_error(
            estimate.fidelity, theta
        )
        tomography_estimated_infidelities[index] = tomography.infidelity_hat
        tomography_infidelity_standard_errors[index] = tomography.infidelity_standard_error

        bell_d_theory[index] = _theory_true_bell_d(theta, resource_error_rate, d=DISTANCE)
        coherence_c_squared_theory[index] = _theory_true_coherence_squared(
            theta, resource_error_rate, d=DISTANCE
        )
        true_infidelities[index] = 1.0 - _theory_true_fidelity(
            theta, resource_error_rate, d=DISTANCE
        )

        elapsed = time.perf_counter() - point_start
        print(
            f"[repeated Bell backend={bell_backend}, coherence_backend={coherence_backend}] "
            f"operation noise p={operation_error_rate}, theta/pi={theta_over_pi:.4f}: "
            f"bell_d_hat={bell_d_hat[index]:.4e} "
            f"(theory={bell_d_theory[index]:.4e}, se={bell_d_standard_errors[index]:.2e}), "
            f"coherence_c2_hat={coherence_c_squared_hat[index]:.4e} "
            f"(theory={coherence_c_squared_theory[index]:.4e}, "
            f"se={coherence_c_squared_standard_errors[index]:.2e}), "
            f"infidelity_hat={estimated_infidelities[index]:.6f} "
            f"(true={true_infidelities[index]:.6f}, "
            f"se={infidelity_standard_errors[index]:.2e}), "
            f"state_tomography_hat={tomography_estimated_infidelities[index]:.6f} "
            f"(raw_copies={tomography.raw_copies_used}, "
            f"se={tomography_infidelity_standard_errors[index]:.2e}), "
            f"projection-pass rate={bell_projection_pass_rates[index]:.3f}, "
            "repeated-Bell acceptance given projection="
            f"{repeated_bell_acceptance_rates[index]:.3f}, "
            f"elapsed={elapsed:.2f}s"
        )

    group_elapsed = time.perf_counter() - group_start
    print(
        f"=== repeated Bell operation noise p={operation_error_rate}: "
        f"done, elapsed={group_elapsed:.2f}s ==="
    )

    return RepeatedLogicalFidelitySweepResult(
        theta_over_pi=theta_axis,
        bell_d_hat=bell_d_hat,
        bell_d_standard_errors=bell_d_standard_errors,
        bell_projection_pass_rates=bell_projection_pass_rates,
        repeated_bell_acceptance_rates=repeated_bell_acceptance_rates,
        bell_d_theory=bell_d_theory,
        coherence_c_squared_hat=coherence_c_squared_hat,
        coherence_c_squared_standard_errors=coherence_c_squared_standard_errors,
        coherence_c_squared_theory=coherence_c_squared_theory,
        estimated_infidelities=estimated_infidelities,
        infidelity_standard_errors=infidelity_standard_errors,
        true_infidelities=true_infidelities,
        tomography_estimated_infidelities=tomography_estimated_infidelities,
        tomography_infidelity_standard_errors=tomography_infidelity_standard_errors,
    )


def run_repeated_logical_fidelity_operation_sweep(
    theta_over_pi_values: Sequence[float] | np.ndarray,
    *,
    operation_error_rates: Sequence[float] = REPEATED_OPERATION_ERROR_RATES,
    resource_error_rate: float = REPEATED_RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = REPEATED_BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = REPEATED_PAULI_SHOTS_PER_BASIS,
    parity_rounds: int = REPEATED_BELL_PARITY_ROUNDS,
    qec_cycles_per_parity: int = REPEATED_BELL_QEC_CYCLES_PER_PARITY,
    bell_backend: str = REPEATED_BELL_BACKEND,
    coherence_backend: str = REPEATED_COHERENCE_BACKEND,
    tomography_total_raw_copies: int | None = None,
    tomography_backend: str = REPEATED_TOMOGRAPHY_BACKEND,
    bell_threads: int = REPEATED_RUST_WORKER_THREADS,
    metal_batch_size: int = REPEATED_METAL_BATCH_SIZE,
    seed: int | None = RUST_RANDOM_SEED,
) -> dict[float, RepeatedLogicalFidelitySweepResult]:
    """Run repeated logical Bell fidelity sweeps for all selected operation rates."""
    return {
        operation_error_rate: run_repeated_logical_fidelity_sweep(
            theta_over_pi_values,
            operation_error_rate=operation_error_rate,
            resource_error_rate=resource_error_rate,
            bell_raw_attempts=bell_raw_attempts,
            pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
            parity_rounds=parity_rounds,
            qec_cycles_per_parity=qec_cycles_per_parity,
            bell_backend=bell_backend,
            coherence_backend=coherence_backend,
            tomography_total_raw_copies=tomography_total_raw_copies,
            tomography_backend=tomography_backend,
            bell_threads=bell_threads,
            metal_batch_size=metal_batch_size,
            seed=seed,
        )
        for operation_error_rate in operation_error_rates
    }


def run_repeated_logical_fidelity_sweep_demo(
    theta_over_pi_values: Sequence[float] | None = None,
    *,
    operation_error_rates: Sequence[float] = REPEATED_OPERATION_ERROR_RATES,
    resource_error_rate: float = REPEATED_RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = REPEATED_BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = REPEATED_PAULI_SHOTS_PER_BASIS,
    parity_rounds: int = REPEATED_BELL_PARITY_ROUNDS,
    qec_cycles_per_parity: int = REPEATED_BELL_QEC_CYCLES_PER_PARITY,
    bell_backend: str = REPEATED_BELL_BACKEND,
    coherence_backend: str = REPEATED_COHERENCE_BACKEND,
    tomography_total_raw_copies: int | None = None,
    tomography_backend: str = REPEATED_TOMOGRAPHY_BACKEND,
    bell_threads: int = REPEATED_RUST_WORKER_THREADS,
    metal_batch_size: int = REPEATED_METAL_BATCH_SIZE,
    output_dir: str | Path | None = None,
) -> dict[float, RepeatedLogicalFidelitySweepResult]:
    """Run the repeated logical Bell fidelity sweep and save Bell/coherence/fidelity plots."""
    theta_axis = (
        np.asarray(THETA_OVER_PI_VALUES, dtype=float)
        if theta_over_pi_values is None
        else np.asarray(theta_over_pi_values, dtype=float)
    )
    results_by_operation_rate = run_repeated_logical_fidelity_operation_sweep(
        theta_axis,
        operation_error_rates=operation_error_rates,
        resource_error_rate=resource_error_rate,
        bell_raw_attempts=bell_raw_attempts,
        pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
        parity_rounds=parity_rounds,
        qec_cycles_per_parity=qec_cycles_per_parity,
        bell_backend=bell_backend,
        coherence_backend=coherence_backend,
        tomography_total_raw_copies=tomography_total_raw_copies,
        tomography_backend=tomography_backend,
        bell_threads=bell_threads,
        metal_batch_size=metal_batch_size,
    )
    theory_source = results_by_operation_rate.get(0.0)

    output_dir = _timestamped_logical_output_dir() if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving logical outputs under {output_dir}")
    base_suffix = (
        f"d{DISTANCE}_pos-{PERTURBED_POSITION}_repeated-bell-{bell_raw_attempts}"
        f"_pauli-{pauli_raw_attempts_per_basis}_rounds-{parity_rounds}"
        f"_qec-per-parity-{qec_cycles_per_parity}"
        f"_bell-backend-{bell_backend}_coherence-backend-{coherence_backend}"
        f"_tomography-backend-{tomography_backend}"
    )
    if bell_backend == "metal":
        base_suffix += f"_metal-batch-{metal_batch_size}"
    proposed_copies_per_point = (2 * bell_raw_attempts) + (
        len(PAULI_BASES) * pauli_raw_attempts_per_basis
    )
    tomography_copies_per_point = (
        proposed_copies_per_point
        if tomography_total_raw_copies is None
        else tomography_total_raw_copies
    )

    for operation_error_rate in sorted(results_by_operation_rate):
        result = results_by_operation_rate[operation_error_rate]
        suffix = f"{base_suffix}_operation-{operation_error_rate}"

        bell_path = _save_multi_rate_sweep_plot(
            theta_axis,
            {operation_error_rate: (result.bell_d_hat, result.bell_d_standard_errors)},
            None if theory_source is None else theory_source.bell_d_theory,
            output_dir / f"logical_repeated_bell_d_{suffix}.pdf",
            title=(
                f"Repeated logical Bell "
                f"($d={DISTANCE}$, resource prep. error $p_{{\\mathrm{{prep.}}}}={resource_error_rate})$"
            ),
            ylabel=r"$\hat{d} = F(1-F) - |c|^2$",
        )
        coherence_path = _save_multi_rate_sweep_plot(
            theta_axis,
            {
                operation_error_rate: (
                    result.coherence_c_squared_hat,
                    result.coherence_c_squared_standard_errors,
                )
            },
            None if theory_source is None else theory_source.coherence_c_squared_theory,
            output_dir / f"logical_repeated_coherence_c2_{suffix}.pdf",
            title=(
                f"Logical coherence "
                f"($d={DISTANCE}$, resource prep. error $p_{{\\mathrm{{prep.}}}}={resource_error_rate})$"
            ),
            ylabel=r"$|\hat{c}|^2$",
        )
        fidelity_path = _save_multi_rate_sweep_plot(
            theta_axis,
            {
                operation_error_rate: (
                    result.estimated_infidelities,
                    result.infidelity_standard_errors,
                )
            },
            None if theory_source is None else theory_source.true_infidelities,
            output_dir / f"logical_repeated_fidelity_{suffix}.pdf",
            title=(
                f"Logical fidelity "
                f"($d={DISTANCE}$, resource prep. error $p_{{\\mathrm{{prep.}}}}={resource_error_rate})$"
            ),
            ylabel="Infidelity",
            comparison_series_by_operation_rate={
                operation_error_rate: (
                    result.tomography_estimated_infidelities,
                    result.tomography_infidelity_standard_errors,
                )
            },
            primary_series_name="Repeated Bell protocol",
            comparison_series_name="State tomography",
            copies_per_primary_point=proposed_copies_per_point,
            copies_per_comparison_point=tomography_copies_per_point,
        )

        print(f"[operation noise p={operation_error_rate}] saved repeated Bell plot={bell_path}")
        print(f"[operation noise p={operation_error_rate}] saved coherence plot={coherence_path}")
        print(f"[operation noise p={operation_error_rate}] saved fidelity plot={fidelity_path}")

    return results_by_operation_rate


def _parse_args() -> argparse.Namespace:
    """Parse command-line options for direct repeated logical Bell runs."""
    parser = argparse.ArgumentParser(
        description="Run the repeated logical Bell fidelity sweep and save plots."
    )
    parser.add_argument("--theta-over-pi", type=float, nargs="+", default=None)
    parser.add_argument("--resource-p", type=float, default=REPEATED_RESOURCE_ERROR_RATE)
    parser.add_argument(
        "--operation-p", type=float, nargs="+", default=REPEATED_OPERATION_ERROR_RATES
    )
    parser.add_argument("--bell-shots", type=int, default=REPEATED_BELL_SHOTS)
    parser.add_argument("--pauli-shots", type=int, default=REPEATED_PAULI_SHOTS_PER_BASIS)
    parser.add_argument("--parity-rounds", type=int, default=REPEATED_BELL_PARITY_ROUNDS)
    parser.add_argument(
        "--qec-cycles-per-parity",
        type=int,
        default=REPEATED_BELL_QEC_CYCLES_PER_PARITY,
    )
    parser.add_argument(
        "--bell-backend", choices=("python", "rust", "metal"), default=REPEATED_BELL_BACKEND
    )
    parser.add_argument(
        "--coherence-backend",
        choices=("python", "rust", "metal"),
        default=REPEATED_COHERENCE_BACKEND,
    )
    parser.add_argument(
        "--tomography-backend",
        choices=("python", "rust", "metal"),
        default=REPEATED_TOMOGRAPHY_BACKEND,
    )
    parser.add_argument("--tomography-copies", type=int, default=None)
    parser.add_argument("--threads", type=int, default=REPEATED_RUST_WORKER_THREADS)
    parser.add_argument("--metal-batch-size", type=int, default=REPEATED_METAL_BATCH_SIZE)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    """Run the repeated logical Bell fidelity sweep from the command line."""
    args = _parse_args()
    output_dir = _timestamped_logical_output_dir() if args.output_dir is None else args.output_dir
    log_path = output_dir / "logical_repeated_bell_run_log.txt"
    with tee_stdout_to_file(log_path) as saved_log_path:
        print(f"Saving repeated logical Bell log to {saved_log_path}")
        print(
            f"Repeated Bell schedule: parity rounds={args.parity_rounds}, "
            f"QEC cycles before each parity={args.qec_cycles_per_parity}, "
            f"Metal batch size={args.metal_batch_size}"
        )
        total_start = time.perf_counter()
        run_repeated_logical_fidelity_sweep_demo(
            theta_over_pi_values=args.theta_over_pi,
            operation_error_rates=args.operation_p,
            resource_error_rate=args.resource_p,
            bell_raw_attempts=args.bell_shots,
            pauli_raw_attempts_per_basis=args.pauli_shots,
            parity_rounds=args.parity_rounds,
            qec_cycles_per_parity=args.qec_cycles_per_parity,
            bell_backend=args.bell_backend,
            coherence_backend=args.coherence_backend,
            tomography_total_raw_copies=args.tomography_copies,
            tomography_backend=args.tomography_backend,
            bell_threads=args.threads,
            metal_batch_size=args.metal_batch_size,
            output_dir=output_dir,
        )
        total_elapsed = time.perf_counter() - total_start
        print(f"Total runtime: {total_elapsed:.2f}s ({total_elapsed / 60:.2f} min)")


if __name__ == "__main__":
    main()
