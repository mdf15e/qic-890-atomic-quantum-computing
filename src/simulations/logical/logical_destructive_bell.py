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
from qulacs.gate import Measurement

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[3]))

from src.models.surface_code import MultiPatchSurfaceCode
from src.simulations.logging_utils import tee_stdout_to_file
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
    _project_patch_to_code_space,
    _save_multi_rate_sweep_plot,
    _target_theta_to_physical_alpha,
    _theory_true_bell_d,
    _theory_true_coherence_squared,
    _theory_true_fidelity,
    _timestamped_logical_output_dir,
    estimate_logical_coherence,
)
from src.simulations.logical.logical_coherence import LogicalCoherenceEstimate
from src.simulations.logical.logical_flammia_liu import (
    FLAMMIA_LIU_BACKEND,
    LogicalFlammiaLiuEstimate,
    comparison_raw_copy_budget,
    estimate_logical_flammia_liu_fidelity,
    resolve_flammia_liu_raw_copy_budget,
)
from src.simulations.logical.logical_repeated_bell import (
    _prepare_two_rotated_resource_patches,
    measure_logical_two_patch_parity_once,
)
from src.simulations.logical.logical_rust import (
    run_metal_destructive_bell_chunk,
    run_rust_destructive_bell_chunk,
)
from src.simulations.physical.physical import (
    PhysicalFidelityEstimate,
    combine_physical_fidelity_estimates,
    estimate_bell_d_standard_error,
    estimate_coherence_squared_standard_error,
    estimate_infidelity_standard_error,
)
from src.simulations.physical.physical_bell import BellEstimate


# ==========================================
# Single-ZZ / destructive-XX Bell configuration
# ==========================================
THETA_OVER_PI_VALUES: list[float] = [0.01, 0.02, 0.03, 0.04, 0.05]
DESTRUCTIVE_BELL_RESOURCE_ERROR_RATE: float = RESOURCE_ERROR_RATE
DESTRUCTIVE_BELL_OPERATION_ERROR_RATES: list[float] = list(OPERATION_ERROR_RATES)
DESTRUCTIVE_BELL_SHOTS: int = BELL_SHOTS
DESTRUCTIVE_PAULI_SHOTS_PER_BASIS: int = PAULI_SHOTS_PER_BASIS
DESTRUCTIVE_BELL_BACKEND: str = "metal"
DESTRUCTIVE_COHERENCE_BACKEND: str = COHERENCE_SIMULATION_BACKEND
DESTRUCTIVE_DFE_BACKEND: str = FLAMMIA_LIU_BACKEND
DESTRUCTIVE_BELL_RUST_WORKER_THREADS: int = RUST_WORKER_THREADS
DESTRUCTIVE_BELL_METAL_BATCH_SIZE: int = 4
LOG_FILENAME = "logical_destructive_bell_run_log.txt"


@dataclass(frozen=True)
class DestructiveBellMeasurementOutcome:
    """One logical ZZ result and the decoded XX result when ZZ is minus."""

    xx_minus_bit: int | None
    zz_minus_bit: int

    @property
    def singlet_detected(self) -> bool:
        """Return whether both logical Bell parities identify the singlet sector."""
        return self.xx_minus_bit == 1 and self.zz_minus_bit == 1


@dataclass(frozen=True)
class DestructiveLogicalBellEstimate:
    """Logical Bell estimate from one ancilla ZZ measurement and destructive XX."""

    bell: BellEstimate
    raw_attempts: int
    projection_accepted_count: int

    @property
    def d_hat(self) -> float:
        """Return the singlet frequency after resource-state projection."""
        return self.bell.d_hat

    @property
    def raw_copies_used(self) -> int:
        """Return the number of raw resource-state copies consumed."""
        return 2 * self.raw_attempts

    @property
    def projection_pass_rate(self) -> float:
        """Return the fraction of attempts whose two patches passed projection."""
        return self.projection_accepted_count / self.raw_attempts


@dataclass(frozen=True)
class DestructiveLogicalBellSweepResult:
    """Single-ZZ / destructive-XX Bell results for one operation-error rate."""

    theta_over_pi: np.ndarray
    bell_d_hat: np.ndarray
    bell_d_standard_errors: np.ndarray
    projection_pass_rates: np.ndarray
    bell_d_theory: np.ndarray


@dataclass(frozen=True)
class DestructiveLogicalFidelityEstimate:
    """Combined fidelity estimate using the destructive logical Bell analyzer."""

    bell: DestructiveLogicalBellEstimate
    coherence: LogicalCoherenceEstimate
    fidelity: PhysicalFidelityEstimate

    @property
    def raw_copies_used(self) -> int:
        """Return raw resource copies consumed by both estimator components."""
        return self.bell.raw_copies_used + self.coherence.raw_copies_used


@dataclass(frozen=True)
class DestructiveLogicalFidelitySweepResult:
    """Destructive Bell protocol and DFE results for one operation-error rate."""

    theta_over_pi: np.ndarray
    bell_d_hat: np.ndarray
    bell_d_standard_errors: np.ndarray
    projection_pass_rates: np.ndarray
    bell_d_theory: np.ndarray
    coherence_c_squared_hat: np.ndarray
    coherence_c_squared_standard_errors: np.ndarray
    coherence_c_squared_theory: np.ndarray
    estimated_infidelities: np.ndarray
    infidelity_standard_errors: np.ndarray
    true_infidelities: np.ndarray
    flammia_liu_estimated_infidelities: np.ndarray
    flammia_liu_infidelity_standard_errors: np.ndarray
    flammia_liu_estimates: tuple[LogicalFlammiaLiuEstimate, ...]


def measure_logical_x_destructive_decoded(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    patch_idx: int,
    *,
    readout_error_rate: float = 0.0,
    reg_offset: int = 768,
) -> int:
    """Destructively measure and decode one patch's logical X eigenvalue."""
    if not 0 <= patch_idx < multi.n_patches:
        raise ValueError("patch_idx is outside the available patch range.")
    if not 0.0 <= readout_error_rate <= 1.0:
        raise ValueError("readout_error_rate must satisfy 0 <= value <= 1.")

    patch = multi.patch(patch_idx)
    qubit_offset = multi.patch_offset(patch_idx)
    circuit = QuantumCircuit(multi.n_qubit())
    for local_qubit in range(multi.d**2):
        global_qubit = qubit_offset + local_qubit
        circuit.add_H_gate(global_qubit)
        circuit.add_gate(Measurement(global_qubit, reg_offset + local_qubit))
    circuit.update_quantum_state(state)

    outcomes = [
        state.get_classical_value(reg_offset + local_qubit)
        ^ int(np.random.random() < readout_error_rate)
        for local_qubit in range(multi.d**2)
    ]
    bp_syndrome = {
        tuple(support): sum(outcomes[local_qubit] for local_qubit in support) % 2
        for support in patch._get_Bp_position()
    }
    raw_parity = sum(outcomes[local_qubit] for local_qubit in range(0, multi.d**2, multi.d)) % 2
    return raw_parity ^ patch.decode_z_error(bp_syndrome)


def measure_destructive_logical_bell(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    *,
    operation_error_rate: float = 0.0,
    reg_offset: int = 512,
) -> DestructiveBellMeasurementOutcome:
    """Measure logical ZZ once and read out logical XX only when ZZ is minus."""
    if multi.n_patches < 2:
        raise ValueError("destructive Bell measurement requires at least two patches.")
    if not 0.0 <= operation_error_rate <= 1.0:
        raise ValueError("operation_error_rate must satisfy 0 <= value <= 1.")

    zz_bit = measure_logical_two_patch_parity_once(
        multi,
        state,
        "Z",
        operation_error_rate=operation_error_rate,
        reg_idx=reg_offset,
    )
    if zz_bit == 0:
        return DestructiveBellMeasurementOutcome(
            xx_minus_bit=None,
            zz_minus_bit=0,
        )
    x_control = measure_logical_x_destructive_decoded(
        multi,
        state,
        0,
        readout_error_rate=operation_error_rate,
        reg_offset=reg_offset + 1,
    )
    x_target = measure_logical_x_destructive_decoded(
        multi,
        state,
        1,
        readout_error_rate=operation_error_rate,
        reg_offset=reg_offset + 1 + multi.d**2,
    )
    return DestructiveBellMeasurementOutcome(
        xx_minus_bit=x_control ^ x_target,
        zz_minus_bit=zz_bit,
    )


def destructive_logical_bell_estimate_from_counts(
    *,
    raw_attempts: int,
    projection_accepted_count: int,
    singlet_count: int,
) -> DestructiveLogicalBellEstimate:
    """Build a destructive logical Bell estimate from aggregate counts."""
    if raw_attempts <= 0:
        raise ValueError("raw_attempts must be positive.")
    if not 0 < projection_accepted_count <= raw_attempts:
        raise ValueError("projection_accepted_count must be between 1 and raw_attempts.")
    if not 0 <= singlet_count <= projection_accepted_count:
        raise ValueError("destructive Bell counts are inconsistent.")
    return DestructiveLogicalBellEstimate(
        bell=BellEstimate(
            shots=projection_accepted_count,
            singlet_count=singlet_count,
        ),
        raw_attempts=raw_attempts,
        projection_accepted_count=projection_accepted_count,
    )


def estimate_destructive_logical_bell(
    *,
    theta: float,
    resource_error_rate: float = DESTRUCTIVE_BELL_RESOURCE_ERROR_RATE,
    raw_attempts: int = DESTRUCTIVE_BELL_SHOTS,
    operation_error_rate: float = 0.0,
    seed: int | None = RUST_RANDOM_SEED,
    backend: str = DESTRUCTIVE_BELL_BACKEND,
    threads: int = DESTRUCTIVE_BELL_RUST_WORKER_THREADS,
    metal_batch_size: int = DESTRUCTIVE_BELL_METAL_BATCH_SIZE,
) -> DestructiveLogicalBellEstimate:
    """Estimate logical singlet probability with single-ZZ / destructive-XX readout."""
    if raw_attempts <= 0:
        raise ValueError("raw_attempts must be positive.")
    if not 0.0 <= resource_error_rate <= 1.0:
        raise ValueError("resource_error_rate must satisfy 0 <= value <= 1.")
    if not 0.0 <= operation_error_rate <= 1.0:
        raise ValueError("operation_error_rate must satisfy 0 <= value <= 1.")
    if threads <= 0:
        raise ValueError("threads must be positive.")
    if metal_batch_size <= 0:
        raise ValueError("metal_batch_size must be positive.")

    if backend in {"rust", "metal"}:
        if DISTANCE != 3:
            raise ValueError("Fast destructive Bell backends currently support DISTANCE=3.")
        rust_seed = secrets.randbits(64) if seed is None else seed
        chunk_runner = (
            run_rust_destructive_bell_chunk
            if backend == "rust"
            else run_metal_destructive_bell_chunk
        )
        chunk_arguments: dict[str, Any] = dict(
            alpha=_target_theta_to_physical_alpha(theta, path_length=DISTANCE),
            resource_error_rate=resource_error_rate,
            operation_error_rate=operation_error_rate,
            shots=raw_attempts,
            seed=rust_seed,
            threads=threads,
        )
        if backend == "metal":
            chunk_arguments["batch_size"] = metal_batch_size
        projection_accepted_count, singlet_count = chunk_runner(**chunk_arguments)
        if projection_accepted_count == 0:
            raise RuntimeError("no logical resource-state pairs passed code-space projection.")
        return destructive_logical_bell_estimate_from_counts(
            raw_attempts=raw_attempts,
            projection_accepted_count=projection_accepted_count,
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
            multi,
            state,
            patch_idx=0,
            projection_error_rate=operation_error_rate,
        ) and _project_patch_to_code_space(
            multi,
            state,
            patch_idx=1,
            projection_error_rate=operation_error_rate,
        )
        if not projection_accepted:
            continue
        projection_accepted_count += 1
        if measure_destructive_logical_bell(
            multi,
            state,
            operation_error_rate=operation_error_rate,
        ).singlet_detected:
            singlet_count += 1

    if projection_accepted_count == 0:
        raise RuntimeError("no logical resource-state pairs passed code-space projection.")
    return destructive_logical_bell_estimate_from_counts(
        raw_attempts=raw_attempts,
        projection_accepted_count=projection_accepted_count,
        singlet_count=singlet_count,
    )


def estimate_destructive_logical_fidelity(
    *,
    theta: float,
    resource_error_rate: float = DESTRUCTIVE_BELL_RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = DESTRUCTIVE_BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = DESTRUCTIVE_PAULI_SHOTS_PER_BASIS,
    operation_error_rate: float = 0.0,
    bell_backend: str = DESTRUCTIVE_BELL_BACKEND,
    coherence_backend: str = DESTRUCTIVE_COHERENCE_BACKEND,
    bell_seed: int | None = RUST_RANDOM_SEED,
    coherence_seed: int | None = RUST_RANDOM_SEED,
    threads: int = DESTRUCTIVE_BELL_RUST_WORKER_THREADS,
    metal_batch_size: int = DESTRUCTIVE_BELL_METAL_BATCH_SIZE,
) -> DestructiveLogicalFidelityEstimate:
    """Combine destructive logical Bell data with logical coherence estimation."""
    bell = estimate_destructive_logical_bell(
        theta=theta,
        resource_error_rate=resource_error_rate,
        raw_attempts=bell_raw_attempts,
        operation_error_rate=operation_error_rate,
        seed=bell_seed,
        backend=bell_backend,
        threads=threads,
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
        bias_correct_coherence=True,
    )
    return DestructiveLogicalFidelityEstimate(
        bell=bell,
        coherence=coherence,
        fidelity=fidelity,
    )


def run_destructive_logical_fidelity_sweep(
    theta_over_pi_values: Sequence[float] | np.ndarray,
    *,
    operation_error_rate: float,
    resource_error_rate: float = DESTRUCTIVE_BELL_RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = DESTRUCTIVE_BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = DESTRUCTIVE_PAULI_SHOTS_PER_BASIS,
    flammia_liu_total_raw_copies: int | None = None,
    bell_backend: str = DESTRUCTIVE_BELL_BACKEND,
    coherence_backend: str = DESTRUCTIVE_COHERENCE_BACKEND,
    flammia_liu_backend: str = DESTRUCTIVE_DFE_BACKEND,
    threads: int = DESTRUCTIVE_BELL_RUST_WORKER_THREADS,
    metal_batch_size: int = DESTRUCTIVE_BELL_METAL_BATCH_SIZE,
    seed: int | None = RUST_RANDOM_SEED,
) -> DestructiveLogicalFidelitySweepResult:
    """Compare the destructive Bell protocol with DFE at one operation-error rate."""
    theta_axis = np.asarray(theta_over_pi_values, dtype=float)
    if theta_axis.ndim != 1 or theta_axis.size == 0:
        raise ValueError("theta_over_pi_values must be a nonempty one-dimensional sequence.")
    dfe_copies = resolve_flammia_liu_raw_copy_budget(
        bell_raw_attempts,
        pauli_raw_attempts_per_basis,
        flammia_liu_total_raw_copies,
    )

    bell_d_hat = np.empty(theta_axis.size)
    bell_d_standard_errors = np.empty(theta_axis.size)
    projection_pass_rates = np.empty(theta_axis.size)
    bell_d_theory = np.empty(theta_axis.size)
    coherence_c_squared_hat = np.empty(theta_axis.size)
    coherence_c_squared_standard_errors = np.empty(theta_axis.size)
    coherence_c_squared_theory = np.empty(theta_axis.size)
    estimated_infidelities = np.empty(theta_axis.size)
    infidelity_standard_errors = np.empty(theta_axis.size)
    true_infidelities = np.empty(theta_axis.size)
    dfe_infidelities = np.empty(theta_axis.size)
    dfe_standard_errors = np.empty(theta_axis.size)
    dfe_estimates: list[LogicalFlammiaLiuEstimate] = []
    sweep_seeds = (
        None
        if seed is None
        else np.random.SeedSequence(seed).generate_state(theta_axis.size, dtype=np.uint64)
    )

    for index, theta_over_pi in enumerate(theta_axis):
        point_start = time.perf_counter()
        theta = float(theta_over_pi * np.pi)
        point_seed = None if sweep_seeds is None else int(sweep_seeds[index])
        if point_seed is None:
            bell_seed = coherence_seed = dfe_seed = None
        else:
            component_seeds = np.random.SeedSequence(point_seed).generate_state(
                3,
                dtype=np.uint64,
            )
            bell_seed, coherence_seed, dfe_seed = map(int, component_seeds)

        proposed = estimate_destructive_logical_fidelity(
            theta=theta,
            resource_error_rate=resource_error_rate,
            bell_raw_attempts=bell_raw_attempts,
            pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
            operation_error_rate=operation_error_rate,
            bell_backend=bell_backend,
            coherence_backend=coherence_backend,
            bell_seed=bell_seed,
            coherence_seed=coherence_seed,
            threads=threads,
            metal_batch_size=metal_batch_size,
        )
        dfe = estimate_logical_flammia_liu_fidelity(
            theta=theta,
            resource_error_rate=resource_error_rate,
            total_raw_copies=dfe_copies,
            operation_error_rate=operation_error_rate,
            backend=flammia_liu_backend,
            seed=dfe_seed,
        )
        dfe_estimates.append(dfe)

        bell_d_hat[index] = proposed.bell.d_hat
        bell_d_standard_errors[index] = estimate_bell_d_standard_error(proposed.bell.bell)
        projection_pass_rates[index] = proposed.bell.projection_pass_rate
        bell_d_theory[index] = _theory_true_bell_d(
            theta,
            resource_error_rate,
            d=DISTANCE,
        )
        coherence_c_squared_hat[index] = proposed.coherence.coherence.coherence_squared_unbiased
        coherence_c_squared_standard_errors[index] = estimate_coherence_squared_standard_error(
            proposed.coherence.coherence,
            theta,
            bias_correct_coherence=proposed.fidelity.used_bias_correction,
        )
        coherence_c_squared_theory[index] = _theory_true_coherence_squared(
            theta,
            resource_error_rate,
            d=DISTANCE,
        )
        estimated_infidelities[index] = proposed.fidelity.infidelity_hat
        infidelity_standard_errors[index] = estimate_infidelity_standard_error(
            proposed.fidelity,
            theta,
        )
        true_infidelities[index] = 1.0 - _theory_true_fidelity(
            theta,
            resource_error_rate,
            d=DISTANCE,
        )
        dfe_infidelities[index] = dfe.infidelity_hat
        dfe_standard_errors[index] = dfe.infidelity_standard_error

        elapsed = time.perf_counter() - point_start
        print(
            f"[destructive_bell_backend={bell_backend}, "
            f"coherence_backend={coherence_backend}, dfe_backend={flammia_liu_backend}] "
            f"operation noise p={operation_error_rate}, theta/pi={theta_over_pi:.4f}: "
            f"destructive-Bell infidelity={estimated_infidelities[index]:.6f} "
            f"(true={true_infidelities[index]:.6f}, "
            f"s.e.={infidelity_standard_errors[index]:.2e}), "
            f"Flammia-Liu infidelity={dfe_infidelities[index]:.6f} "
            f"(s.e.={dfe_standard_errors[index]:.2e}), "
            f"projection-pass rate={projection_pass_rates[index]:.3f}, "
            f"DFE raw copies={dfe.raw_copies_used}, accepted={dfe.accepted_copies_used}, "
            f"elapsed={elapsed:.2f}s"
        )

    return DestructiveLogicalFidelitySweepResult(
        theta_over_pi=theta_axis,
        bell_d_hat=bell_d_hat,
        bell_d_standard_errors=bell_d_standard_errors,
        projection_pass_rates=projection_pass_rates,
        bell_d_theory=bell_d_theory,
        coherence_c_squared_hat=coherence_c_squared_hat,
        coherence_c_squared_standard_errors=coherence_c_squared_standard_errors,
        coherence_c_squared_theory=coherence_c_squared_theory,
        estimated_infidelities=estimated_infidelities,
        infidelity_standard_errors=infidelity_standard_errors,
        true_infidelities=true_infidelities,
        flammia_liu_estimated_infidelities=dfe_infidelities,
        flammia_liu_infidelity_standard_errors=dfe_standard_errors,
        flammia_liu_estimates=tuple(dfe_estimates),
    )


def run_destructive_logical_bell_sweep(
    theta_over_pi_values: Sequence[float] | np.ndarray,
    *,
    operation_error_rate: float,
    resource_error_rate: float = DESTRUCTIVE_BELL_RESOURCE_ERROR_RATE,
    raw_attempts: int = DESTRUCTIVE_BELL_SHOTS,
    backend: str = DESTRUCTIVE_BELL_BACKEND,
    threads: int = DESTRUCTIVE_BELL_RUST_WORKER_THREADS,
    metal_batch_size: int = DESTRUCTIVE_BELL_METAL_BATCH_SIZE,
    seed: int | None = RUST_RANDOM_SEED,
) -> DestructiveLogicalBellSweepResult:
    """Run the destructive logical Bell estimator over the requested target angles."""
    theta_axis = np.asarray(theta_over_pi_values, dtype=float)
    if theta_axis.ndim != 1 or theta_axis.size == 0:
        raise ValueError("theta_over_pi_values must be a nonempty one-dimensional sequence.")

    d_hat = np.empty(theta_axis.size)
    standard_errors = np.empty(theta_axis.size)
    projection_pass_rates = np.empty(theta_axis.size)
    theory = np.empty(theta_axis.size)
    sweep_seeds = (
        None
        if seed is None
        else np.random.SeedSequence(seed).generate_state(theta_axis.size, dtype=np.uint64)
    )

    for index, theta_over_pi in enumerate(theta_axis):
        point_start = time.perf_counter()
        theta = float(theta_over_pi * np.pi)
        point_seed = None if sweep_seeds is None else int(sweep_seeds[index])
        estimate = estimate_destructive_logical_bell(
            theta=theta,
            resource_error_rate=resource_error_rate,
            raw_attempts=raw_attempts,
            operation_error_rate=operation_error_rate,
            seed=point_seed,
            backend=backend,
            threads=threads,
            metal_batch_size=metal_batch_size,
        )
        d_hat[index] = estimate.d_hat
        standard_errors[index] = estimate_bell_d_standard_error(estimate.bell)
        projection_pass_rates[index] = estimate.projection_pass_rate
        theory[index] = _theory_true_bell_d(theta, resource_error_rate, d=DISTANCE)
        elapsed = time.perf_counter() - point_start
        print(
            f"[destructive_bell_backend={backend}] operation noise p={operation_error_rate}, "
            f"theta/pi={theta_over_pi:.4f}: bell_d_hat={d_hat[index]:.4e} "
            f"(theory={theory[index]:.4e}, s.e.={standard_errors[index]:.2e}), "
            f"projection-pass rate={projection_pass_rates[index]:.3f}, "
            f"elapsed={elapsed:.2f}s"
        )

    return DestructiveLogicalBellSweepResult(
        theta_over_pi=theta_axis,
        bell_d_hat=d_hat,
        bell_d_standard_errors=standard_errors,
        projection_pass_rates=projection_pass_rates,
        bell_d_theory=theory,
    )


def run_destructive_logical_bell_demo(
    theta_over_pi_values: Sequence[float] | None = None,
    *,
    operation_error_rates: Sequence[float] = DESTRUCTIVE_BELL_OPERATION_ERROR_RATES,
    resource_error_rate: float = DESTRUCTIVE_BELL_RESOURCE_ERROR_RATE,
    raw_attempts: int = DESTRUCTIVE_BELL_SHOTS,
    backend: str = DESTRUCTIVE_BELL_BACKEND,
    threads: int = DESTRUCTIVE_BELL_RUST_WORKER_THREADS,
    metal_batch_size: int = DESTRUCTIVE_BELL_METAL_BATCH_SIZE,
    seed: int | None = RUST_RANDOM_SEED,
    output_dir: str | Path | None = None,
) -> dict[float, DestructiveLogicalBellSweepResult]:
    """Run the destructive logical Bell sweep and save one plot per error rate."""
    theta_axis = np.asarray(
        THETA_OVER_PI_VALUES if theta_over_pi_values is None else theta_over_pi_values,
        dtype=float,
    )
    results = {
        operation_error_rate: run_destructive_logical_bell_sweep(
            theta_axis,
            operation_error_rate=operation_error_rate,
            resource_error_rate=resource_error_rate,
            raw_attempts=raw_attempts,
            backend=backend,
            threads=threads,
            metal_batch_size=metal_batch_size,
            seed=seed,
        )
        for operation_error_rate in operation_error_rates
    }
    theory_source = results.get(0.0)
    destination = _timestamped_logical_output_dir() if output_dir is None else Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Saving destructive logical Bell outputs under {destination}")

    base_suffix = (
        f"d{DISTANCE}_pos-{PERTURBED_POSITION}_single-zz-destructive-xx-"
        f"{raw_attempts}_bell-backend-{backend}"
    )
    if backend == "metal":
        base_suffix += f"_metal-batch-{metal_batch_size}"
    for operation_error_rate in sorted(results):
        result = results[operation_error_rate]
        path = _save_multi_rate_sweep_plot(
            theta_axis,
            {
                operation_error_rate: (
                    result.bell_d_hat,
                    result.bell_d_standard_errors,
                )
            },
            None if theory_source is None else theory_source.bell_d_theory,
            destination
            / f"logical_destructive_bell_d_{base_suffix}_operation-{operation_error_rate}.pdf",
            title=(
                f"logical Bell "
                f"($d={DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={resource_error_rate}$)"
            ),
            ylabel=r"$\hat{d} = F(1-F) - |c|^2$",
        )
        print(f"[operation noise p={operation_error_rate}] saved Bell plot={path}")
    return results


def run_destructive_logical_fidelity_demo(
    theta_over_pi_values: Sequence[float] | None = None,
    *,
    operation_error_rates: Sequence[float] = DESTRUCTIVE_BELL_OPERATION_ERROR_RATES,
    resource_error_rate: float = DESTRUCTIVE_BELL_RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = DESTRUCTIVE_BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = DESTRUCTIVE_PAULI_SHOTS_PER_BASIS,
    flammia_liu_total_raw_copies: int | None = None,
    bell_backend: str = DESTRUCTIVE_BELL_BACKEND,
    coherence_backend: str = DESTRUCTIVE_COHERENCE_BACKEND,
    flammia_liu_backend: str = DESTRUCTIVE_DFE_BACKEND,
    threads: int = DESTRUCTIVE_BELL_RUST_WORKER_THREADS,
    metal_batch_size: int = DESTRUCTIVE_BELL_METAL_BATCH_SIZE,
    seed: int | None = RUST_RANDOM_SEED,
    output_dir: str | Path | None = None,
) -> dict[float, DestructiveLogicalFidelitySweepResult]:
    """Run the destructive Bell and DFE comparison and save its three figures."""
    theta_axis = np.asarray(
        THETA_OVER_PI_VALUES if theta_over_pi_values is None else theta_over_pi_values,
        dtype=float,
    )
    dfe_copies = resolve_flammia_liu_raw_copy_budget(
        bell_raw_attempts,
        pauli_raw_attempts_per_basis,
        flammia_liu_total_raw_copies,
    )
    results: dict[float, DestructiveLogicalFidelitySweepResult] = {}
    for operation_error_rate in operation_error_rates:
        start = time.perf_counter()
        print(
            f"=== destructive Bell versus DFE, operation noise p={operation_error_rate}: "
            f"starting {theta_axis.size} theta/pi points ==="
        )
        results[operation_error_rate] = run_destructive_logical_fidelity_sweep(
            theta_axis,
            operation_error_rate=operation_error_rate,
            resource_error_rate=resource_error_rate,
            bell_raw_attempts=bell_raw_attempts,
            pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
            flammia_liu_total_raw_copies=dfe_copies,
            bell_backend=bell_backend,
            coherence_backend=coherence_backend,
            flammia_liu_backend=flammia_liu_backend,
            threads=threads,
            metal_batch_size=metal_batch_size,
            seed=seed,
        )
        elapsed = time.perf_counter() - start
        print(
            f"=== destructive Bell versus DFE, operation noise p={operation_error_rate}: "
            f"done, elapsed={elapsed:.2f}s ==="
        )

    theory_source = results.get(0.0)
    destination = _timestamped_logical_output_dir() if output_dir is None else Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Saving destructive logical Bell versus DFE outputs under {destination}")
    proposed_copies = comparison_raw_copy_budget(
        bell_raw_attempts,
        pauli_raw_attempts_per_basis,
    )
    base_suffix = (
        f"d{DISTANCE}_pos-{PERTURBED_POSITION}_single-zz-destructive-xx-"
        f"{bell_raw_attempts}_pauli-{pauli_raw_attempts_per_basis}_"
        f"bell-backend-{bell_backend}_coherence-backend-{coherence_backend}_"
        f"dfe-backend-{flammia_liu_backend}"
    )
    if bell_backend == "metal":
        base_suffix += f"_metal-batch-{metal_batch_size}"

    for operation_error_rate in sorted(results):
        result = results[operation_error_rate]
        suffix = f"{base_suffix}_operation-{operation_error_rate}"
        bell_path = _save_multi_rate_sweep_plot(
            theta_axis,
            {
                operation_error_rate: (
                    result.bell_d_hat,
                    result.bell_d_standard_errors,
                )
            },
            None if theory_source is None else theory_source.bell_d_theory,
            destination / f"logical_destructive_bell_d_{suffix}.pdf",
            title=(
                f"logical Bell "
                f"($d={DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={resource_error_rate}$)"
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
            destination / f"logical_destructive_coherence_c2_{suffix}.pdf",
            title=(
                f"Logical coherence ($d={DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={resource_error_rate}$)"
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
            destination / f"logical_destructive_fidelity_flammia_liu_{suffix}.pdf",
            title=(
                f"Logical fidelity ($d={DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={resource_error_rate}$)"
            ),
            ylabel="Infidelity",
            comparison_series_by_operation_rate={
                operation_error_rate: (
                    result.flammia_liu_estimated_infidelities,
                    result.flammia_liu_infidelity_standard_errors,
                )
            },
            primary_series_name="Bell + coherence protocol",
            comparison_series_name="Flammia-Liu DFE",
            copies_per_primary_point=proposed_copies,
            copies_per_comparison_point=dfe_copies,
        )
        print(f"[operation noise p={operation_error_rate}] saved Bell plot={bell_path}")
        print(f"[operation noise p={operation_error_rate}] saved coherence plot={coherence_path}")
        print(f"[operation noise p={operation_error_rate}] saved fidelity plot={fidelity_path}")
    return results


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line options for the destructive logical Bell simulation."""
    parser = argparse.ArgumentParser(
        description="Run one logical ZZ measurement followed by destructive logical XX."
    )
    parser.add_argument("--theta-over-pi", type=float, nargs="+", default=None)
    parser.add_argument("--resource-p", type=float, default=DESTRUCTIVE_BELL_RESOURCE_ERROR_RATE)
    parser.add_argument(
        "--operation-p",
        type=float,
        nargs="+",
        default=DESTRUCTIVE_BELL_OPERATION_ERROR_RATES,
    )
    parser.add_argument("--bell-shots", type=int, default=DESTRUCTIVE_BELL_SHOTS)
    parser.add_argument(
        "--pauli-shots",
        type=int,
        default=DESTRUCTIVE_PAULI_SHOTS_PER_BASIS,
    )
    parser.add_argument(
        "--bell-backend",
        choices=("python", "rust", "metal"),
        default=DESTRUCTIVE_BELL_BACKEND,
    )
    parser.add_argument("--threads", type=int, default=DESTRUCTIVE_BELL_RUST_WORKER_THREADS)
    parser.add_argument(
        "--metal-batch-size",
        type=int,
        default=DESTRUCTIVE_BELL_METAL_BATCH_SIZE,
    )
    parser.add_argument(
        "--coherence-backend",
        choices=("python", "rust", "metal"),
        default=DESTRUCTIVE_COHERENCE_BACKEND,
    )
    parser.add_argument(
        "--dfe-backend",
        choices=("python", "rust", "metal"),
        default=DESTRUCTIVE_DFE_BACKEND,
    )
    parser.add_argument("--dfe-copies", type=int, default=None)
    parser.add_argument("--seed", type=int, default=RUST_RANDOM_SEED)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> Path:
    """Run the destructive logical Bell simulation and save its plot and log."""
    args = _parse_args(argv)
    output_dir = _timestamped_logical_output_dir() if args.output_dir is None else args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / LOG_FILENAME
    with tee_stdout_to_file(log_path) as saved_log_path:
        print(f"Saving destructive logical Bell log to {saved_log_path}")
        print(
            "Bell analyzer: one ancilla ZZ measurement followed by decoded "
            f"destructive XX; Bell backend={args.bell_backend}, "
            f"coherence backend={args.coherence_backend}, DFE backend={args.dfe_backend}"
        )
        total_start = time.perf_counter()
        run_destructive_logical_fidelity_demo(
            theta_over_pi_values=args.theta_over_pi,
            operation_error_rates=args.operation_p,
            resource_error_rate=args.resource_p,
            bell_raw_attempts=args.bell_shots,
            pauli_raw_attempts_per_basis=args.pauli_shots,
            flammia_liu_total_raw_copies=args.dfe_copies,
            bell_backend=args.bell_backend,
            coherence_backend=args.coherence_backend,
            flammia_liu_backend=args.dfe_backend,
            threads=args.threads,
            metal_batch_size=args.metal_batch_size,
            seed=args.seed,
            output_dir=output_dir,
        )
        elapsed = time.perf_counter() - total_start
        print(f"Total runtime: {elapsed:.2f}s ({elapsed / 60.0:.2f} min)")
    return output_dir


if __name__ == "__main__":
    main()
