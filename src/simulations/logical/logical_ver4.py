import math
import secrets
import time
import warnings
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Protocol

import matplotlib.pyplot as plt
import numpy as np
import pymatching
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import DephasingNoise, DepolarizingNoise, RZ, X, Z

from src.models.surface_code import MultiPatchSurfaceCode
from src.simulations.logical.logical_bell_ver3 import (
    LogicalBellEstimate,
    logical_bell_estimate_from_counts,
    measure_logical_bell_ver3_after_cnot,
)
from src.simulations.logical.logical_coherence import (
    COHERENCE_SIMULATION_BACKEND,
    PAULI_BASES,
    LogicalCoherenceEstimate,
    LogicalPauliEstimate,
    combine_logical_pauli_estimates,
    measure_logical_pauli_parity,
)
from src.simulations.logical.logical_rust import (
    run_metal_chunk as _run_metal_chunk,
    run_metal_pauli_chunk as _run_metal_pauli_chunk,
    run_rust_chunk as _run_rust_chunk,
    run_rust_pauli_chunk as _run_rust_pauli_chunk,
)
from src.simulations.logical.logical_katsuda_projection import (
    project_patch_with_katsuda_schedule,
)
from src.simulations.logical.logical_state_tomography import (
    STATE_TOMOGRAPHY_BACKEND,
    LogicalStateTomographyEstimate,
    combine_logical_tomography_estimates,
)
from src.simulations.logging_utils import tee_stdout_to_file
from src.simulations.physical.physical import (
    PhysicalFidelityEstimate,
    combine_physical_fidelity_estimates,
    estimate_bell_d_standard_error,
    estimate_coherence_squared_standard_error,
    estimate_infidelity_standard_error,
)
from src.simulations.physical.physical_state_tomography import allocate_tomography_shots


class _ChunkExecutor(Protocol):
    """Structural type for the subset of Executor used to map chunk tasks.

    ``ProcessPoolExecutor`` satisfies this, as does a synchronous test double
    (e.g. ``_DummyExecutor`` in the test suite) that only implements ``map``.
    """

    def map(self, fn: Callable[[Any], Any], iterable: Iterable[Any]) -> Iterable[Any]: ...


# ==========================================
# Global configurations
# ==========================================
DISTANCE: int = 3
ITERATIONS: int = 2_000
THETA_OVER_PI_VALUES: list[float] = [0.01, 0.05, 0.1]
# Default raw-attempt counts for estimate_logical_bell/estimate_logical_coherence/
# estimate_logical_fidelity. ITERATIONS remains the default only for direct run_protocol calls.
BELL_SHOTS: int = 400_000
PAULI_SHOTS_PER_BASIS: int = 100_000
PERTURBED_POSITION: str = "logical_path"  # "logical_path" or "entire_system"
CHUNK_SIZE: int = 50
QEC_CYCLE_PERIOD: int = 1
IDLE_ERROR_RATE_FACTOR: float = 1.0
RESOURCE_ERROR_RATE: float = 0.005
# Circuit noise outside the code-space projection circuit.
OPERATION_ERROR_RATES: list[float] = [0.001, 0.003, 0.005]
# Two-qubit depolarizing error probabilities in stabilizer-based code-space projection.
PROJECTION_ERROR_RATES: list[float] = [0.001, 0.003, 0.005]
# Default used by direct single-rate function calls; the main sweep uses the full list above.
DEFAULT_PROJECTION_ERROR_RATE: float = 0.005
PROJECTION_ROUNDS: int = 3
# Independent bit-flip probability for every terminal physical measurement outcome.
READOUT_ERROR_RATE: float = 0.000
SIMULATION_BACKEND: str = "metal"  # "python", "rust", or "metal"
DFE_SIMULATION_BACKEND: str = "rust"
RUST_RANDOM_SEED: int | None = None
RUST_WORKER_THREADS: int = 12
METAL_WORKER_THREADS: int = 12

# Destructive parity bit 1 corresponds to the postselected target eigenvalue Z=-1.
POSTSELECT_TARGET_Z_BIT: int = 1

# logical_ver4 differs from logical.py only in the code-space projection.  All
# accelerated paths select the configured number of complete hook-safe Katsuda rounds.
run_rust_chunk = partial(
    _run_rust_chunk,
    hook_safe_projection=True,
    projection_rounds=PROJECTION_ROUNDS,
)
run_metal_chunk = partial(
    _run_metal_chunk,
    hook_safe_projection=True,
    projection_rounds=PROJECTION_ROUNDS,
)
run_rust_pauli_chunk = partial(
    _run_rust_pauli_chunk,
    hook_safe_projection=True,
    projection_rounds=PROJECTION_ROUNDS,
)
run_metal_pauli_chunk = partial(
    _run_metal_pauli_chunk,
    hook_safe_projection=True,
    projection_rounds=PROJECTION_ROUNDS,
)


@dataclass
class TimeScheduleState:
    """Track elapsed coarse time steps for scheduled QEC rounds."""

    elapsed_steps: int = 0


@dataclass(frozen=True)
class LogicalFidelityEstimate:
    """Combined logical Bell/coherence fidelity estimate and preparation diagnostics."""

    bell: LogicalBellEstimate
    coherence: LogicalCoherenceEstimate
    fidelity: PhysicalFidelityEstimate

    @property
    def raw_copies_used(self) -> int:
        return self.bell.raw_copies_used + self.coherence.raw_copies_used

    @property
    def accepted_copies_used(self) -> int:
        return (2 * self.bell.projection_accepted_count) + self.coherence.accepted_copies_used


def _target_theta_to_physical_alpha(theta: float, path_length: int = DISTANCE) -> float:
    """
    Convert target logical angle theta to physical path-rotation angle alpha.

    With the Qulacs convention used below, RZ(-2*alpha) = exp(-i*alpha*Z).
    In the d=3 case this gives
      theta = arcsin(sqrt(sin^6(alpha)/(sin^6(alpha)+cos^6(alpha)))).
    The paper uses exp(+i*alpha*Z), which reverses all logical-angle signs.
    For general path length d (= code distance in this setup):
      |tan(alpha)|^d = |tan(theta)|.
    """
    if not np.isfinite(theta):
        raise ValueError("theta must be a finite real number.")
    if abs(theta) >= (np.pi / 2):
        raise ValueError("theta must satisfy |theta| < pi/2.")
    if path_length <= 0:
        raise ValueError("path_length must be a positive integer.")
    if theta == 0.0:
        return 0.0

    alpha_abs = np.arctan(abs(np.tan(theta)) ** (1.0 / path_length))
    return np.copysign(alpha_abs, theta)


def _theta_k_from_alpha(alpha: float, d: int, k: int) -> float:
    """
    Compute the accepted logical angle theta^(k) for exactly k path-Z faults.

    The simulator applies exp(-i*alpha*Z) on every path qubit.  After a
    weight-k path-Z fault and code-space projection, the amplitudes are

      (-i)^k cos^(d-k)(alpha) sin^k(alpha) |+_L> and
      (-i)^(d-k) cos^k(alpha) sin^(d-k)(alpha) |-_L>.

    Keeping these phases is essential: for d=3 and positive alpha, the
    k=0 and k=1 logical angles have opposite signs.
    """
    if d < 1:
        raise ValueError("d must be positive.")
    if k < 0 or k > d:
        raise ValueError("k must satisfy 0 <= k <= d.")

    sin_a = np.sin(alpha)
    cos_a = np.cos(alpha)
    plus_amplitude = ((-1j) ** k) * (cos_a ** (d - k)) * (sin_a**k)
    minus_amplitude = ((-1j) ** (d - k)) * (cos_a**k) * (sin_a ** (d - k))
    denominator = np.sqrt((abs(plus_amplitude) ** 2) + (abs(minus_amplitude) ** 2))
    if denominator == 0.0:
        return 0.0
    if abs(plus_amplitude) < 1.0e-15:
        return float(np.pi / 2)

    # Remove the global phase by making the |+_L> amplitude real-positive.
    phase_to_real_plus = np.conj(plus_amplitude) / abs(plus_amplitude)
    rotated_minus = minus_amplitude * phase_to_real_plus
    if not np.isclose(rotated_minus.real, 0.0, atol=1.0e-12):
        raise ValueError("Projected branch is not a rotation magic state for this distance.")
    return float(np.arctan2(rotated_minus.imag, abs(plus_amplitude)))


def _theory_clean_branch_weight(alpha: float, epsilon: float, d: int) -> float:
    """Return the clean accepted-branch weight for the simulator's path-Z noise model."""
    sin2 = np.sin(alpha) ** 2
    cos2 = np.cos(alpha) ** 2
    z_error_rate = epsilon / 3.0
    return float(((1.0 - z_error_rate) ** d) * ((cos2**d) + (sin2**d)))


def _theory_mutated_branch_weight(alpha: float, epsilon: float, d: int, k: int) -> float:
    """Return the accepted-branch weight for exactly k simulated path-Z faults."""
    if k < 1 or k > d:
        raise ValueError("k must satisfy 1 <= k <= d.")

    sin2 = np.sin(alpha) ** 2
    cos2 = np.cos(alpha) ** 2
    z_error_rate = epsilon / 3.0
    path_fault_pattern = math.comb(d, k) * (z_error_rate**k) * ((1.0 - z_error_rate) ** (d - k))
    landing_weight = (cos2 ** (d - k)) * (sin2**k) + (cos2**k) * (sin2 ** (d - k))
    return float(path_fault_pattern * landing_weight)


def _theory_branch_distribution(
    theta: float, epsilon: float, d: int = DISTANCE
) -> tuple[list[float], list[float]]:
    """Return per-branch acceptance probabilities and accepted angles for one noisy resource.

    After code-space projection, one logical resource is a classical mixture over k=0..d
    path-Z faults with weights from _theory_clean/_mutated_branch_weight and accepted
    angles theta^(k) from _theta_k_from_alpha.
    """
    if epsilon < 0.0 or epsilon >= 1.0:
        raise ValueError("epsilon must satisfy 0 <= epsilon < 1.")

    alpha = _target_theta_to_physical_alpha(theta, path_length=d)
    weights = [_theory_clean_branch_weight(alpha, epsilon, d)]
    weights.extend(_theory_mutated_branch_weight(alpha, epsilon, d, k) for k in range(1, d + 1))
    branch_angles = [_theta_k_from_alpha(alpha, d, k) for k in range(d + 1)]

    total_weight = sum(weights)
    if total_weight == 0.0:
        return [float("nan")] * len(weights), branch_angles
    probabilities = [weight / total_weight for weight in weights]
    return probabilities, branch_angles


def _theory_true_fidelity(theta: float, epsilon: float, d: int = DISTANCE) -> float:
    """Return the exact single-resource fidelity <m_theta|rho|m_theta> for the branch mixture.

    Each branch |m_theta^(k)> relates to the reference angle theta by
    |m_theta^(k)> = cos(delta_k)|m_theta> + i sin(delta_k)|m_theta_perp>, delta_k = theta^(k) - theta,
    so F = sum_k p_k cos^2(delta_k) for the mixture rho = sum_k p_k |m_theta^(k)><m_theta^(k)|.
    """
    probabilities, branch_angles = _theory_branch_distribution(theta, epsilon, d)
    return float(
        sum(
            probability * (np.cos(angle - theta) ** 2)
            for probability, angle in zip(probabilities, branch_angles, strict=True)
        )
    )


def _theory_true_coherence_squared(theta: float, epsilon: float, d: int = DISTANCE) -> float:
    """Return the exact single-resource |c|^2 for the branch mixture.

    With delta_k = theta^(k) - theta, c = -i/2 sum_k p_k sin(2 delta_k) for the mixture, so
    |c|^2 is the square of that (real) coefficient.
    """
    probabilities, branch_angles = _theory_branch_distribution(theta, epsilon, d)
    c_imaginary_part = -0.5 * sum(
        probability * np.sin(2.0 * (angle - theta))
        for probability, angle in zip(probabilities, branch_angles, strict=True)
    )
    return float(c_imaginary_part**2)


def _theory_true_bell_d(theta: float, epsilon: float, d: int = DISTANCE) -> float:
    """Return the exact single-resource d = F(1-F) - |c|^2 for the branch mixture.

    This is the quantity estimated by LogicalBellEstimate.d_hat rather than the
    target-postselected conditional X=-1 probability.
    """
    fidelity = _theory_true_fidelity(theta, epsilon, d)
    return fidelity * (1.0 - fidelity) - _theory_true_coherence_squared(theta, epsilon, d)


def _theory_single_patch_acceptance_probability(
    theta: float, epsilon: float, d: int = DISTANCE
) -> float:
    """Return the theoretical probability that one noisy resource patch passes code-space
    projection (the sum of branch weights before normalization)."""
    alpha = _target_theta_to_physical_alpha(theta, path_length=d)
    weights = [_theory_clean_branch_weight(alpha, epsilon, d)]
    weights.extend(_theory_mutated_branch_weight(alpha, epsilon, d, k) for k in range(1, d + 1))
    return float(sum(weights))


def _theory_true_pauli_means(
    theta: float, epsilon: float, d: int = DISTANCE
) -> tuple[float, float, float]:
    """Return the theoretical absolute (not theta-relative) <X>, <Y>, <Z> for the branch mixture.

    Every pure branch |m_theta^(k)> = [e^{i theta^(k)}|0> + e^{-i theta^(k)}|1>]/sqrt(2) lies on
    the equator of the Bloch sphere, so <Z>=0 identically for every branch (and hence for the
    mixture); <X>=cos(2 theta^(k)) and <Y>=-sin(2 theta^(k)) per branch, averaged with the
    branch probabilities.
    """
    probabilities, branch_angles = _theory_branch_distribution(theta, epsilon, d)
    x_mean = float(
        sum(
            probability * np.cos(2.0 * angle)
            for probability, angle in zip(probabilities, branch_angles, strict=True)
        )
    )
    y_mean = float(
        sum(
            -probability * np.sin(2.0 * angle)
            for probability, angle in zip(probabilities, branch_angles, strict=True)
        )
    )
    return x_mean, y_mean, 0.0


def required_raw_attempts_for_precision(
    theta_over_pi_values: Sequence[float],
    *,
    target_relative_precision: float = 0.05,
    resource_error_rate: float = RESOURCE_ERROR_RATE,
    d: int = DISTANCE,
) -> dict[float, int]:
    """Return the shared raw-attempt count (for both Bell and each Pauli basis) needed so that
    the delta-method standard error on epsilon_fid is target_relative_precision * epsilon_fid,
    per theta/pi, at zero circuit-level operation noise.

    Assumes bell_raw_attempts == pauli_raw_attempts_per_basis (matching BELL_SHOTS ==
    PAULI_SHOTS_PER_BASIS), and uses the theoretical (noiseless-estimator) variance per
    accepted shot together with the theoretical single-patch code-space-projection acceptance
    probability to convert accepted-shot variance into a raw-attempt count.
    """
    required_raw_attempts: dict[float, int] = {}
    for theta_over_pi in theta_over_pi_values:
        theta = float(theta_over_pi * np.pi)
        fidelity = _theory_true_fidelity(theta, resource_error_rate, d)
        coherence_squared = _theory_true_coherence_squared(theta, resource_error_rate, d)
        bell_d = fidelity * (1.0 - fidelity) - coherence_squared
        s = fidelity * (1.0 - fidelity)
        epsilon_fid = 1.0 - fidelity

        x_mean, y_mean, z_mean = _theory_true_pauli_means(theta, resource_error_rate, d)
        sin_weight = float(np.sin(2.0 * theta))
        cos_weight = float(np.cos(2.0 * theta))
        # Large-N bias-corrected gradient (shots/(shots-1) -> 1).
        x_gradient = 0.5 * ((sin_weight**2) * x_mean + sin_weight * cos_weight * y_mean)
        y_gradient = 0.5 * ((cos_weight**2) * y_mean + sin_weight * cos_weight * x_mean)
        z_gradient = 0.5 * z_mean

        bell_variance_per_accepted_shot = bell_d * (1.0 - bell_d)
        coherence_variance_per_accepted_shot = (
            (x_gradient**2) * (1.0 - x_mean**2)
            + (y_gradient**2) * (1.0 - y_mean**2)
            + (z_gradient**2) * (1.0 - z_mean**2)
        )

        acceptance_probability = _theory_single_patch_acceptance_probability(
            theta, resource_error_rate, d
        )
        discriminant = 1.0 - 4.0 * s
        target_s_standard_error = target_relative_precision * epsilon_fid * math.sqrt(discriminant)
        target_s_variance = target_s_standard_error**2

        required_raw_attempts[theta_over_pi] = math.ceil(
            (
                bell_variance_per_accepted_shot / (acceptance_probability**2)
                + coherence_variance_per_accepted_shot / acceptance_probability
            )
            / target_s_variance
        )
    return required_raw_attempts


def _patch_data_qubits(multi: MultiPatchSurfaceCode, patch_idx: int) -> list[int]:
    """Return global data-qubit indices for one patch."""
    offset = multi.patch_offset(patch_idx)
    return [offset + local_idx for local_idx in range(multi.d**2)]


def _all_data_qubits(multi: MultiPatchSurfaceCode) -> list[int]:
    """Return global data-qubit indices for all patches."""
    qubits: list[int] = []
    for patch_idx in range(multi.n_patches):
        qubits.extend(_patch_data_qubits(multi, patch_idx))
    return qubits


def _build_logical_rotation_circuit(
    multi: MultiPatchSurfaceCode,
    patch_idx: int,
    alpha: float,
) -> tuple[QuantumCircuit, set[int]]:
    """
    Build circuit for logical-path rotation:
    product over path qubits of exp(-i*alpha*Z) implemented as RZ(-2*alpha).
    """
    offset = multi.patch_offset(patch_idx)
    d = multi.d

    if PERTURBED_POSITION not in ("logical_path", "entire_system"):
        raise ValueError("PERTURBED_POSITION must be 'logical_path' or 'entire_system'.")

    circuit = QuantumCircuit(multi.n_qubit())
    rz_angle = -2 * alpha
    rotate_all = PERTURBED_POSITION == "entire_system"
    active_qubits: set[int] = set()

    for local_idx in range(d**2):
        q_idx = offset + local_idx
        if rotate_all or (local_idx < d):
            circuit.add_gate(RZ(q_idx, rz_angle))
            active_qubits.add(q_idx)

    return circuit, active_qubits


def _apply_data_noise_for_time_step(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    active_qubits: set[int],
    active_error_rate: float,
    idle_error_rate: float,
) -> None:
    """Apply active or idle depolarizing noise to every data qubit for one time step."""
    circuit = QuantumCircuit(multi.n_qubit())
    for q_idx in _all_data_qubits(multi):
        if q_idx in active_qubits:
            p = active_error_rate
        else:
            p = idle_error_rate
        if p > 0:
            circuit.add_gate(DepolarizingNoise(q_idx, p))
    circuit.update_quantum_state(state)


def _build_logical_path_z_noise_circuit(
    multi: MultiPatchSurfaceCode,
    path_qubits: set[int],
    z_error_rate: float,
) -> QuantumCircuit:
    """Build a reusable stochastic Z-noise circuit for logical-path preparation."""
    circuit = QuantumCircuit(multi.n_qubit())
    if z_error_rate > 0:
        for q_idx in sorted(path_qubits):
            circuit.add_gate(DephasingNoise(q_idx, z_error_rate))
    return circuit


def _apply_logical_path_z_noise_for_time_step(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    path_qubits: set[int],
    z_error_rate: float,
    noise_circuit: QuantumCircuit | None = None,
) -> None:
    """Apply stochastic Z errors only to logical-path qubits for one preparation time step."""
    circuit = noise_circuit
    if circuit is None:
        circuit = _build_logical_path_z_noise_circuit(multi, path_qubits, z_error_rate)
    circuit.update_quantum_state(state)


def _advance_schedule_and_maybe_qec(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    schedule: TimeScheduleState,
    operation_error_rate: float,
) -> None:
    """Advance the coarse time schedule and run QEC if the cycle period is reached."""
    schedule.elapsed_steps += 1
    if QEC_CYCLE_PERIOD <= 0:
        return
    if schedule.elapsed_steps % QEC_CYCLE_PERIOD == 0:
        _error_correct_all_patches(multi, state, operation_error_rate)


def _finish_time_step(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    schedule: TimeScheduleState,
    active_qubits: set[int],
    active_error_rate: float,
    base_error_rate: float,
) -> None:
    """Apply time-step noise, advance the schedule, and run QEC if the cycle period is reached."""
    idle_error_rate = IDLE_ERROR_RATE_FACTOR * base_error_rate
    _apply_data_noise_for_time_step(
        multi=multi,
        state=state,
        active_qubits=active_qubits,
        active_error_rate=active_error_rate,
        idle_error_rate=idle_error_rate,
    )
    _advance_schedule_and_maybe_qec(multi, state, schedule, base_error_rate)


def _apply_parallel_rotation_time_step(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    rotation_circuits: list[QuantumCircuit],
    active_qubits: set[int],
    schedule: TimeScheduleState,
    resource_error_rate: float,
    operation_error_rate: float,
    logical_path_z_noise_circuit: QuantumCircuit | None = None,
) -> None:
    """Apply disjoint patch rotations as one coarse time step."""
    for circuit in rotation_circuits:
        circuit.update_quantum_state(state)
    if PERTURBED_POSITION == "logical_path":
        _apply_logical_path_z_noise_for_time_step(
            multi=multi,
            state=state,
            path_qubits=active_qubits,
            z_error_rate=resource_error_rate / 3.0,
            noise_circuit=logical_path_z_noise_circuit,
        )
        schedule.elapsed_steps += 1
        return
    _finish_time_step(
        multi=multi,
        state=state,
        schedule=schedule,
        active_qubits=active_qubits,
        active_error_rate=resource_error_rate,
        base_error_rate=operation_error_rate,
    )


def _apply_transversal_cnot_time_step(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    control_patch: int,
    target_patch: int,
    schedule: TimeScheduleState,
    p: float,
) -> None:
    """Apply transversal CNOT as one coarse time step and advance scheduled QEC."""
    multi.apply_transversal_CNOT(state, control_patch=control_patch, target_patch=target_patch, p=p)
    active_qubits = set(_patch_data_qubits(multi, control_patch))
    active_qubits.update(_patch_data_qubits(multi, target_patch))
    _finish_time_step(
        multi=multi,
        state=state,
        schedule=schedule,
        active_qubits=active_qubits,
        active_error_rate=0.0,
        base_error_rate=p,
    )


def _apply_terminal_transversal_cnot(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    control_patch: int,
    target_patch: int,
    operation_error_rate: float,
) -> None:
    """Apply the final transversal CNOT immediately before destructive readout."""
    multi.apply_transversal_CNOT(
        state,
        control_patch=control_patch,
        target_patch=target_patch,
        p=operation_error_rate,
    )


def _build_recovery_matching(
    d: int,
    stabilizer_positions: list[list[int]],
) -> pymatching.Matching:
    """Build an MWPM graph whose fault ids are physical data-qubit indices."""
    matching = pymatching.Matching()
    boundary_nodes: set[int] = set()
    next_node_id = len(stabilizer_positions)

    for q_id in range(d**2):
        nodes = [n_id for n_id, pos in enumerate(stabilizer_positions) if q_id in pos]
        if len(nodes) == 2:
            matching.add_edge(nodes[0], nodes[1], fault_ids=q_id)
        elif len(nodes) == 1:
            boundary_node = next_node_id
            next_node_id += 1
            boundary_nodes.add(boundary_node)
            matching.add_edge(nodes[0], boundary_node, fault_ids=q_id)
        else:
            raise ValueError(f"Unexpected detector degree for data qubit {q_id}: {len(nodes)}")

    if boundary_nodes:
        matching.set_boundary_nodes(boundary_nodes)
    return matching


def _get_recovery_matching(multi: MultiPatchSurfaceCode, stabs_type: str) -> pymatching.Matching:
    """Return a cached physical-recovery MWPM graph for As or Bp syndromes."""
    cache_name = f"_logical_recovery_matching_{stabs_type}"
    cached = getattr(multi, cache_name, None)
    if cached is not None:
        return cached

    patch = multi.patch(0)
    if stabs_type == "As":
        stabilizer_positions = patch._get_As_position()
    elif stabs_type == "Bp":
        stabilizer_positions = patch._get_Bp_position()
    else:
        raise ValueError("stabs_type must be 'As' or 'Bp'.")

    matching = _build_recovery_matching(multi.d, stabilizer_positions)
    setattr(multi, cache_name, matching)
    return matching


def _apply_x_recovery(
    state: QuantumState,
    correction: np.ndarray,
    qubit_offset: int,
    d: int,
) -> None:
    """Apply the X recovery chain indicated by a physical-qubit correction vector."""
    for local_idx, bit in enumerate(correction[: d**2]):
        if int(bit) & 1:
            X(qubit_offset + local_idx).update_quantum_state(state)


def _apply_z_recovery(
    state: QuantumState,
    correction: np.ndarray,
    qubit_offset: int,
    d: int,
) -> None:
    """Apply the Z recovery chain indicated by a physical-qubit correction vector."""
    for local_idx, bit in enumerate(correction[: d**2]):
        if int(bit) & 1:
            Z(qubit_offset + local_idx).update_quantum_state(state)


def _error_correct_patch(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    patch_idx: int,
    operation_error_rate: float,
) -> None:
    """Run one noisy syndrome-extraction and physical-recovery round."""
    patch = multi.patch(patch_idx)
    ancilla_idx = multi.ancilla_index(patch_idx)
    offset = multi.patch_offset(patch_idx)

    as_syndrome = patch.measure_stabilizers(
        state,
        stabs_type="As",
        ancilla_idx=ancilla_idx,
        reg_offset=0,
        p=operation_error_rate,
        qubit_offset=offset,
        circuit_n_qubit=multi.n_qubit(),
    )
    if any(as_syndrome.values()):
        x_recovery = _get_recovery_matching(multi, "As").decode(list(as_syndrome.values()))
        _apply_x_recovery(state, x_recovery, offset, multi.d)

    bp_syndrome = patch.measure_stabilizers(
        state,
        stabs_type="Bp",
        ancilla_idx=ancilla_idx,
        reg_offset=len(as_syndrome),
        p=operation_error_rate,
        qubit_offset=offset,
        circuit_n_qubit=multi.n_qubit(),
    )
    if any(bp_syndrome.values()):
        z_recovery = _get_recovery_matching(multi, "Bp").decode(list(bp_syndrome.values()))
        _apply_z_recovery(state, z_recovery, offset, multi.d)


def _error_correct_all_patches(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    operation_error_rate: float,
) -> None:
    """Run one scheduled QEC round on every patch."""
    for patch_idx in range(multi.n_patches):
        _error_correct_patch(multi, state, patch_idx, operation_error_rate)


def _project_patch_to_code_space(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    patch_idx: int,
    projection_error_rate: float,
) -> bool:
    """
    Project one patch onto the ground-state/code subspace by post-selecting
    all measured stabilizers to +1 (parity bit 0).
    """
    return project_patch_with_katsuda_schedule(
        multi,
        state,
        patch_idx=patch_idx,
        projection_error_rate=projection_error_rate,
        rounds=PROJECTION_ROUNDS,
    )


def _run_single_trial_with_context(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    prepared_state: QuantumState,
    rotation_circuit_control: QuantumCircuit,
    rotation_circuit_target: QuantumCircuit,
    rotation_active_qubits: set[int],
    resource_error_rate: float,
    operation_error_rate: float,
    projection_error_rate: float = DEFAULT_PROJECTION_ERROR_RATE,
    readout_error_rate: float = READOUT_ERROR_RATE,
    logical_path_z_noise_circuit: QuantumCircuit | None = None,
) -> tuple[bool, bool, int]:
    """Run one trial using prebuilt objects to reduce per-shot overhead."""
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
        multi, state, patch_idx=0, projection_error_rate=projection_error_rate
    ) and _project_patch_to_code_space(
        multi, state, patch_idx=1, projection_error_rate=projection_error_rate
    )
    if not projection_accepted:
        return False, False, 0

    _apply_terminal_transversal_cnot(
        multi=multi,
        state=state,
        control_patch=0,
        target_patch=1,
        operation_error_rate=operation_error_rate,
    )

    bell_outcome = measure_logical_bell_ver3_after_cnot(
        multi,
        state,
        readout_error_rate=readout_error_rate,
    )
    if not bell_outcome.target_z_postselected:
        return True, False, 0
    assert bell_outcome.control_x_minus_bit is not None
    return True, True, bell_outcome.control_x_minus_bit


def _run_chunk_worker(args: tuple[float, float, float, float, float, int]) -> tuple[int, int, int]:
    """
    Worker wrapper: run a chunk of trials and return aggregated counts:
    (projection_accepted_count, target_z_postselected_count, x_minus_count).
    """
    (
        theta,
        resource_error_rate,
        operation_error_rate,
        projection_error_rate,
        readout_error_rate,
        chunk_iter,
    ) = args
    alpha = _target_theta_to_physical_alpha(theta, path_length=DISTANCE)
    projection_accepted_count = 0
    target_z_postselected_count = 0
    x_minus_count = 0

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

    state = QuantumState(multi.n_qubit())
    for _ in range(chunk_iter):
        projection_accepted, target_postselected, control_x_minus_bit = (
            _run_single_trial_with_context(
                multi=multi,
                state=state,
                prepared_state=prepared_state,
                rotation_circuit_control=rotation_circuit_control,
                rotation_circuit_target=rotation_circuit_target,
                rotation_active_qubits=rotation_active_qubits,
                resource_error_rate=resource_error_rate,
                operation_error_rate=operation_error_rate,
                projection_error_rate=projection_error_rate,
                readout_error_rate=readout_error_rate,
                logical_path_z_noise_circuit=logical_path_z_noise_circuit,
            )
        )
        if projection_accepted:
            projection_accepted_count += 1
        if target_postselected:
            target_z_postselected_count += 1
            # Destructive logical-X parity bit 1 corresponds to X=-1.
            if control_x_minus_bit == 1:
                x_minus_count += 1

    return projection_accepted_count, target_z_postselected_count, x_minus_count


def estimate_logical_pauli_basis(
    *,
    theta: float,
    resource_error_rate: float,
    basis: str,
    raw_attempts: int = PAULI_SHOTS_PER_BASIS,
    operation_error_rate: float = 0.0,
    projection_error_rate: float = DEFAULT_PROJECTION_ERROR_RATE,
    readout_error_rate: float = READOUT_ERROR_RATE,
    backend: str = COHERENCE_SIMULATION_BACKEND,
    seed: int | None = RUST_RANDOM_SEED,
) -> LogicalPauliEstimate:
    """Estimate one terminal logical Pauli mean with the selected backend."""
    if raw_attempts <= 0:
        raise ValueError("raw_attempts must be positive.")
    normalized_basis = basis.upper()
    if normalized_basis not in PAULI_BASES:
        raise ValueError(f"basis must be one of {PAULI_BASES}.")

    alpha = _target_theta_to_physical_alpha(theta, path_length=DISTANCE)

    if backend in {"rust", "metal"}:
        if DISTANCE != 3:
            raise ValueError("Rust PoC backend currently supports DISTANCE=3 only.")
        if PERTURBED_POSITION != "logical_path":
            raise ValueError("Rust PoC backend currently supports logical_path only.")
        pauli_seed = secrets.randbits(64) if seed is None else seed
        chunk_runner = run_rust_pauli_chunk if backend == "rust" else run_metal_pauli_chunk
        worker_threads = RUST_WORKER_THREADS if backend == "rust" else METAL_WORKER_THREADS
        projection_accepted_count, minus_count = chunk_runner(
            alpha=alpha,
            resource_error_rate=resource_error_rate,
            operation_error_rate=operation_error_rate,
            projection_error_rate=projection_error_rate,
            basis=normalized_basis,
            shots=raw_attempts,
            seed=pauli_seed,
            threads=worker_threads,
            readout_error_rate=readout_error_rate,
        )
        if projection_accepted_count == 0:
            raise RuntimeError("no logical resource states passed code-space projection.")
        return LogicalPauliEstimate(
            basis=normalized_basis,
            raw_attempts=raw_attempts,
            projection_accepted_count=projection_accepted_count,
            minus_count=minus_count,
        )
    if backend != "python":
        raise ValueError("backend must be 'python', 'rust', or 'metal'.")
    if seed is not None:
        np.random.seed(seed)

    multi = MultiPatchSurfaceCode(d=DISTANCE, noise_model=DepolarizingNoise, n_patches=1)
    prepared_state = QuantumState(multi.n_qubit())
    prepared_state.set_zero_state()
    patch = multi.patch(0)
    patch.prepare_logical_plus_by_circuit(
        prepared_state,
        p=0.0,
        qubit_offset=multi.patch_offset(0),
        circuit_n_qubit=multi.n_qubit(),
    )
    rotation_circuit, rotation_active_qubits = _build_logical_rotation_circuit(
        multi,
        patch_idx=0,
        alpha=alpha,
    )
    logical_path_z_noise_circuit = None
    if PERTURBED_POSITION == "logical_path":
        logical_path_z_noise_circuit = _build_logical_path_z_noise_circuit(
            multi=multi,
            path_qubits=rotation_active_qubits,
            z_error_rate=resource_error_rate / 3.0,
        )

    state = QuantumState(multi.n_qubit())
    projection_accepted_count = 0
    minus_count = 0
    for _ in range(raw_attempts):
        state.load(prepared_state)
        schedule = TimeScheduleState()
        _apply_parallel_rotation_time_step(
            multi=multi,
            state=state,
            rotation_circuits=[rotation_circuit],
            active_qubits=rotation_active_qubits,
            schedule=schedule,
            resource_error_rate=resource_error_rate,
            operation_error_rate=operation_error_rate,
            logical_path_z_noise_circuit=logical_path_z_noise_circuit,
        )
        if not _project_patch_to_code_space(
            multi,
            state,
            patch_idx=0,
            projection_error_rate=projection_error_rate,
        ):
            continue

        projection_accepted_count += 1
        minus_count += measure_logical_pauli_parity(
            patch,
            state,
            normalized_basis,
            reg_offset=64,
            qubit_offset=multi.patch_offset(0),
            readout_error_rate=readout_error_rate,
        )

    if projection_accepted_count == 0:
        raise RuntimeError("no logical resource states passed code-space projection.")
    return LogicalPauliEstimate(
        basis=normalized_basis,
        raw_attempts=raw_attempts,
        projection_accepted_count=projection_accepted_count,
        minus_count=minus_count,
    )


def estimate_logical_coherence(
    *,
    theta: float,
    resource_error_rate: float,
    raw_attempts_per_basis: int = PAULI_SHOTS_PER_BASIS,
    operation_error_rate: float = 0.0,
    projection_error_rate: float = DEFAULT_PROJECTION_ERROR_RATE,
    readout_error_rate: float = READOUT_ERROR_RATE,
    backend: str = COHERENCE_SIMULATION_BACKEND,
    seed: int | None = RUST_RANDOM_SEED,
) -> LogicalCoherenceEstimate:
    """Estimate logical |c|^2 from X/Y/Z measurements with the selected backend."""
    if seed is None:
        basis_seeds: dict[str, int | None] = dict.fromkeys(PAULI_BASES)
    else:
        generated_seeds = np.random.SeedSequence(seed).generate_state(
            len(PAULI_BASES), dtype=np.uint32
        )
        basis_seeds = dict(zip(PAULI_BASES, (int(value) for value in generated_seeds), strict=True))

    estimates = {
        basis: estimate_logical_pauli_basis(
            theta=theta,
            resource_error_rate=resource_error_rate,
            basis=basis,
            raw_attempts=raw_attempts_per_basis,
            operation_error_rate=operation_error_rate,
            projection_error_rate=projection_error_rate,
            readout_error_rate=readout_error_rate,
            backend=backend,
            seed=basis_seeds[basis],
        )
        for basis in PAULI_BASES
    }
    return combine_logical_pauli_estimates(
        estimates["X"],
        estimates["Y"],
        estimates["Z"],
        theta,
    )


def estimate_logical_state_tomography(
    *,
    theta: float,
    resource_error_rate: float,
    total_raw_copies: int,
    operation_error_rate: float = 0.0,
    projection_error_rate: float = DEFAULT_PROJECTION_ERROR_RATE,
    readout_error_rate: float = READOUT_ERROR_RATE,
    backend: str = STATE_TOMOGRAPHY_BACKEND,
    seed: int | None = RUST_RANDOM_SEED,
) -> LogicalStateTomographyEstimate:
    """Estimate a projected logical state using one patch and X/Y/Z measurements."""
    attempts_by_basis = allocate_tomography_shots(total_raw_copies)
    if seed is None:
        basis_seeds: dict[str, int | None] = dict.fromkeys(PAULI_BASES)
    else:
        generated_seeds = np.random.SeedSequence(seed).generate_state(
            len(PAULI_BASES), dtype=np.uint32
        )
        basis_seeds = dict(zip(PAULI_BASES, (int(value) for value in generated_seeds), strict=True))

    estimates = {
        basis: estimate_logical_pauli_basis(
            theta=theta,
            resource_error_rate=resource_error_rate,
            basis=basis,
            raw_attempts=attempts_by_basis[basis],
            operation_error_rate=operation_error_rate,
            projection_error_rate=projection_error_rate,
            readout_error_rate=readout_error_rate,
            backend=backend,
            seed=basis_seeds[basis],
        )
        for basis in PAULI_BASES
    }
    return combine_logical_tomography_estimates(
        estimates["X"],
        estimates["Y"],
        estimates["Z"],
        theta,
    )


def run_protocol(
    theta: float,
    p: float,
    n_iter: int = ITERATIONS,
    executor: _ChunkExecutor | None = None,
    operation_error_rate: float | None = None,
    projection_error_rate: float = DEFAULT_PROJECTION_ERROR_RATE,
    readout_error_rate: float = READOUT_ERROR_RATE,
    backend: str = SIMULATION_BACKEND,
    seed: int | None = RUST_RANDOM_SEED,
) -> tuple[float, float, float]:
    """
    Returns:
    - p_x_minus_given_z_minus: benchmark statistic Pr(X=-1 | Z=-1)
    - target_z_postselection_rate: fraction of trials accepted by the target Z=-1 postselection
    - projection_pass_rate (diagnostic only; not part of acceptance)
    """
    if POSTSELECT_TARGET_Z_BIT != 1:
        raise ValueError("X=-1 benchmark requires POSTSELECT_TARGET_Z_BIT = 1 (Z=-1).")
    if n_iter <= 0:
        return float("nan"), 0.0, 0.0
    if operation_error_rate is None:
        operation_error_rate = p
    if backend in {"rust", "metal"}:
        if DISTANCE != 3:
            raise ValueError("Rust PoC backend currently supports DISTANCE=3 only.")
        if PERTURBED_POSITION != "logical_path":
            raise ValueError("Rust PoC backend currently supports logical_path only.")
        alpha = _target_theta_to_physical_alpha(theta, path_length=DISTANCE)
        rust_seed = secrets.randbits(64) if seed is None else seed
        chunk_runner = run_rust_chunk if backend == "rust" else run_metal_chunk
        worker_threads = RUST_WORKER_THREADS if backend == "rust" else METAL_WORKER_THREADS
        projection_accepted_count, target_z_postselected_count, x_minus_count = chunk_runner(
            alpha=alpha,
            resource_error_rate=p,
            operation_error_rate=operation_error_rate,
            projection_error_rate=projection_error_rate,
            readout_error_rate=readout_error_rate,
            shots=n_iter,
            seed=rust_seed,
            qec_cycle_period=QEC_CYCLE_PERIOD,
            threads=worker_threads,
        )
        projection_pass_rate = projection_accepted_count / n_iter
        target_z_postselection_rate = target_z_postselected_count / n_iter
        if target_z_postselected_count == 0:
            return float("nan"), target_z_postselection_rate, projection_pass_rate
        return (
            x_minus_count / target_z_postselected_count,
            target_z_postselection_rate,
            projection_pass_rate,
        )
    if backend != "python":
        raise ValueError("backend must be 'python', 'rust', or 'metal'.")

    full_chunks, leftover = divmod(n_iter, CHUNK_SIZE)
    tasks: list[tuple[float, float, float, float, float, int]] = [
        (theta, p, operation_error_rate, projection_error_rate, readout_error_rate, CHUNK_SIZE)
    ] * full_chunks
    if leftover:
        tasks.append(
            (theta, p, operation_error_rate, projection_error_rate, readout_error_rate, leftover)
        )

    owns_executor = executor is None
    try:
        if owns_executor:
            executor = ProcessPoolExecutor()

        assert executor is not None
        chunk_results = list(executor.map(_run_chunk_worker, tasks))
    except PermissionError:
        if not owns_executor:
            raise
        warnings.warn(
            "ProcessPoolExecutor raised PermissionError; falling back to sequential execution.",
            RuntimeWarning,
            stacklevel=2,
        )
        chunk_results = [_run_chunk_worker(task) for task in tasks]
    finally:
        if owns_executor and executor is not None:
            assert isinstance(executor, ProcessPoolExecutor)
            executor.shutdown()

    projection_accepted_count, target_z_postselected_count, x_minus_count = map(
        sum, zip(*chunk_results)
    )
    projection_pass_rate = projection_accepted_count / n_iter
    target_z_postselection_rate = target_z_postselected_count / n_iter

    if target_z_postselected_count == 0:
        return float("nan"), target_z_postselection_rate, projection_pass_rate

    p_x_minus_given_z_minus = x_minus_count / target_z_postselected_count
    return p_x_minus_given_z_minus, target_z_postselection_rate, projection_pass_rate


def estimate_logical_bell(
    *,
    theta: float,
    resource_error_rate: float,
    raw_attempts: int = BELL_SHOTS,
    executor: _ChunkExecutor | None = None,
    operation_error_rate: float = 0.0,
    projection_error_rate: float = DEFAULT_PROJECTION_ERROR_RATE,
    readout_error_rate: float = READOUT_ERROR_RATE,
    backend: str = SIMULATION_BACKEND,
    seed: int | None = RUST_RANDOM_SEED,
) -> LogicalBellEstimate:
    """Convert the existing logical Bell benchmark into a projected singlet estimate."""
    conditional_x_minus, target_z_rate, projection_pass_rate = run_protocol(
        theta=theta,
        p=resource_error_rate,
        n_iter=raw_attempts,
        executor=executor,
        operation_error_rate=operation_error_rate,
        projection_error_rate=projection_error_rate,
        readout_error_rate=readout_error_rate,
        backend=backend,
        seed=seed,
    )
    projection_accepted_count = round(projection_pass_rate * raw_attempts)
    target_z_postselected_count = round(target_z_rate * raw_attempts)
    singlet_count = (
        0
        if target_z_postselected_count == 0 or np.isnan(conditional_x_minus)
        else round(conditional_x_minus * target_z_postselected_count)
    )
    return logical_bell_estimate_from_counts(
        raw_attempts=raw_attempts,
        projection_accepted_count=projection_accepted_count,
        target_z_postselected_count=target_z_postselected_count,
        singlet_count=singlet_count,
    )


def estimate_logical_fidelity(
    *,
    theta: float,
    resource_error_rate: float,
    bell_raw_attempts: int = BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = PAULI_SHOTS_PER_BASIS,
    executor: _ChunkExecutor | None = None,
    operation_error_rate: float = 0.0,
    projection_error_rate: float = DEFAULT_PROJECTION_ERROR_RATE,
    readout_error_rate: float = READOUT_ERROR_RATE,
    bell_backend: str = SIMULATION_BACKEND,
    bell_seed: int | None = RUST_RANDOM_SEED,
    coherence_backend: str = COHERENCE_SIMULATION_BACKEND,
    coherence_seed: int | None = RUST_RANDOM_SEED,
    bias_correct_coherence: bool = True,
) -> LogicalFidelityEstimate:
    """Combine logical Bell data with logical-Pauli coherence estimates."""
    bell = estimate_logical_bell(
        theta=theta,
        resource_error_rate=resource_error_rate,
        raw_attempts=bell_raw_attempts,
        executor=executor,
        operation_error_rate=operation_error_rate,
        projection_error_rate=projection_error_rate,
        readout_error_rate=readout_error_rate,
        backend=bell_backend,
        seed=bell_seed,
    )
    coherence = estimate_logical_coherence(
        theta=theta,
        resource_error_rate=resource_error_rate,
        raw_attempts_per_basis=pauli_raw_attempts_per_basis,
        operation_error_rate=operation_error_rate,
        projection_error_rate=projection_error_rate,
        readout_error_rate=readout_error_rate,
        backend=coherence_backend,
        seed=coherence_seed,
    )
    fidelity = combine_physical_fidelity_estimates(
        bell.bell,
        coherence.coherence,
        bias_correct_coherence=bias_correct_coherence,
    )
    return LogicalFidelityEstimate(
        bell=bell,
        coherence=coherence,
        fidelity=fidelity,
    )


@dataclass(frozen=True)
class LogicalFidelitySweepResult:
    """Bell-only, coherence-only, and combined fidelity sweep results over theta/pi.

    Holds results for one fixed operation_error_rate; see run_logical_fidelity_operation_sweep
    for sweeping over several circuit-level noise rates.
    """

    theta_over_pi: np.ndarray
    bell_d_hat: np.ndarray
    bell_d_standard_errors: np.ndarray
    bell_d_theory: np.ndarray
    coherence_c_squared_hat: np.ndarray
    coherence_c_squared_standard_errors: np.ndarray
    coherence_c_squared_theory: np.ndarray
    true_infidelities: np.ndarray
    estimated_infidelities: np.ndarray
    infidelity_standard_errors: np.ndarray
    flammia_liu_estimated_infidelities: np.ndarray
    flammia_liu_infidelity_standard_errors: np.ndarray


def run_logical_fidelity_sweep(
    theta_over_pi_values: Sequence[float] | np.ndarray,
    *,
    resource_error_rate: float = RESOURCE_ERROR_RATE,
    operation_error_rate: float = 0.0,
    projection_error_rate: float = DEFAULT_PROJECTION_ERROR_RATE,
    readout_error_rate: float = READOUT_ERROR_RATE,
    bell_raw_attempts: int = BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = PAULI_SHOTS_PER_BASIS,
    executor: _ChunkExecutor | None = None,
    bell_backend: str = SIMULATION_BACKEND,
    coherence_backend: str = COHERENCE_SIMULATION_BACKEND,
    flammia_liu_total_raw_copies: int | None = None,
    flammia_liu_backend: str = DFE_SIMULATION_BACKEND,
    seed: int | None = RUST_RANDOM_SEED,
) -> LogicalFidelitySweepResult:
    """Estimate logical Bell-only, coherence-only, and combined fidelity over a theta/pi sweep
    at one fixed circuit-level operation_error_rate."""
    theta_values = np.asarray(theta_over_pi_values, dtype=float)
    if theta_values.ndim != 1 or theta_values.size == 0:
        raise ValueError("theta_over_pi_values must be a nonempty one-dimensional sequence.")

    bell_d_hat = np.empty(theta_values.size)
    bell_d_standard_errors = np.empty(theta_values.size)
    bell_d_theory = np.empty(theta_values.size)
    coherence_c_squared_hat = np.empty(theta_values.size)
    coherence_c_squared_standard_errors = np.empty(theta_values.size)
    coherence_c_squared_theory = np.empty(theta_values.size)
    true_infidelities = np.empty(theta_values.size)
    estimated_infidelities = np.empty(theta_values.size)
    infidelity_standard_errors = np.empty(theta_values.size)
    flammia_liu_estimated_infidelities = np.empty(theta_values.size)
    flammia_liu_infidelity_standard_errors = np.empty(theta_values.size)
    if flammia_liu_total_raw_copies is None:
        flammia_liu_total_raw_copies = (2 * bell_raw_attempts) + (
            len(PAULI_BASES) * pauli_raw_attempts_per_basis
        )

    from src.simulations.logical.logical_flammia_liu import (
        estimate_logical_flammia_liu_fidelity,
    )

    sweep_seeds = (
        None
        if seed is None
        else np.random.SeedSequence(seed).generate_state(theta_values.size, dtype=np.uint32)
    )

    for index, theta_over_pi in enumerate(theta_values):
        point_start = time.perf_counter()
        theta = float(theta_over_pi * np.pi)
        theta_seed = None if sweep_seeds is None else int(sweep_seeds[index])
        estimate = estimate_logical_fidelity(
            theta=theta,
            resource_error_rate=resource_error_rate,
            bell_raw_attempts=bell_raw_attempts,
            pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
            executor=executor,
            operation_error_rate=operation_error_rate,
            projection_error_rate=projection_error_rate,
            readout_error_rate=readout_error_rate,
            bell_backend=bell_backend,
            bell_seed=theta_seed,
            coherence_backend=coherence_backend,
            coherence_seed=theta_seed,
        )
        flammia_liu_seed = (
            None
            if theta_seed is None
            else int(np.random.SeedSequence([theta_seed, 1]).generate_state(1)[0])
        )
        flammia_liu = estimate_logical_flammia_liu_fidelity(
            theta=theta,
            resource_error_rate=resource_error_rate,
            total_raw_copies=flammia_liu_total_raw_copies,
            operation_error_rate=operation_error_rate,
            projection_error_rate=projection_error_rate,
            readout_error_rate=readout_error_rate,
            backend=flammia_liu_backend,
            seed=flammia_liu_seed,
            pauli_estimator=estimate_logical_pauli_basis,
        )
        bell_d_hat[index] = estimate.bell.d_hat
        bell_d_standard_errors[index] = estimate_bell_d_standard_error(estimate.bell.bell)
        bell_d_theory[index] = _theory_true_bell_d(theta, resource_error_rate, d=DISTANCE)
        coherence_c_squared_hat[index] = estimate.coherence.coherence.coherence_squared_unbiased
        coherence_c_squared_standard_errors[index] = estimate_coherence_squared_standard_error(
            estimate.coherence.coherence,
            theta,
            bias_correct_coherence=estimate.fidelity.used_bias_correction,
        )
        coherence_c_squared_theory[index] = _theory_true_coherence_squared(
            theta, resource_error_rate, d=DISTANCE
        )
        true_infidelities[index] = 1.0 - _theory_true_fidelity(
            theta, resource_error_rate, d=DISTANCE
        )
        estimated_infidelities[index] = estimate.fidelity.infidelity_hat
        infidelity_standard_errors[index] = estimate_infidelity_standard_error(
            estimate.fidelity, theta
        )
        flammia_liu_estimated_infidelities[index] = flammia_liu.infidelity_hat
        flammia_liu_infidelity_standard_errors[index] = flammia_liu.infidelity_standard_error
        point_elapsed = time.perf_counter() - point_start
        print(
            f"[bell_backend={bell_backend}, coherence_backend={coherence_backend}] "
            f"operation noise p={operation_error_rate}, "
            f"projection noise p={projection_error_rate}, "
            f"readout error p={readout_error_rate}, "
            f"theta/pi={theta_over_pi:.4f} "
            f"(raw_attempts: bell={estimate.bell.raw_attempts}, "
            f"pauli/basis={pauli_raw_attempts_per_basis}): "
            f"bell_d_hat={bell_d_hat[index]:.4e} (theory={bell_d_theory[index]:.4e}, "
            f"se={bell_d_standard_errors[index]:.2e}), "
            f"coherence_c2_hat={coherence_c_squared_hat[index]:.4e} "
            f"(theory={coherence_c_squared_theory[index]:.4e}, "
            f"se={coherence_c_squared_standard_errors[index]:.2e}), "
            f"infidelity_hat={estimated_infidelities[index]:.6f} "
            f"(true={true_infidelities[index]:.6f}, "
            f"se={infidelity_standard_errors[index]:.2e}), "
            f"Flammia-Liu infidelity={flammia_liu_estimated_infidelities[index]:.6f} "
            f"(raw_copies={flammia_liu.raw_copies_used}, "
            f"se={flammia_liu_infidelity_standard_errors[index]:.2e}), "
            f"elapsed={point_elapsed:.2f}s"
        )

    return LogicalFidelitySweepResult(
        theta_over_pi=theta_values,
        bell_d_hat=bell_d_hat,
        bell_d_standard_errors=bell_d_standard_errors,
        bell_d_theory=bell_d_theory,
        coherence_c_squared_hat=coherence_c_squared_hat,
        coherence_c_squared_standard_errors=coherence_c_squared_standard_errors,
        coherence_c_squared_theory=coherence_c_squared_theory,
        true_infidelities=true_infidelities,
        estimated_infidelities=estimated_infidelities,
        infidelity_standard_errors=infidelity_standard_errors,
        flammia_liu_estimated_infidelities=flammia_liu_estimated_infidelities,
        flammia_liu_infidelity_standard_errors=flammia_liu_infidelity_standard_errors,
    )


def run_logical_fidelity_operation_sweep(
    theta_over_pi_values: Sequence[float] | np.ndarray,
    *,
    operation_error_rates: Sequence[float] = OPERATION_ERROR_RATES,
    projection_error_rate: float = DEFAULT_PROJECTION_ERROR_RATE,
    readout_error_rate: float = READOUT_ERROR_RATE,
    resource_error_rate: float = RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = PAULI_SHOTS_PER_BASIS,
    executor: _ChunkExecutor | None = None,
    bell_backend: str = SIMULATION_BACKEND,
    coherence_backend: str = COHERENCE_SIMULATION_BACKEND,
    flammia_liu_total_raw_copies: int | None = None,
    flammia_liu_backend: str = DFE_SIMULATION_BACKEND,
    seed: int | None = RUST_RANDOM_SEED,
) -> dict[float, LogicalFidelitySweepResult]:
    """Run the Bell/coherence/fidelity sweep once per circuit-level operation_error_rate."""
    results: dict[float, LogicalFidelitySweepResult] = {}
    for operation_error_rate in operation_error_rates:
        group_start = time.perf_counter()
        print(
            f"=== operation noise p={operation_error_rate}, "
            f"projection noise p={projection_error_rate}, "
            f"readout error p={readout_error_rate}: "
            f"starting {len(theta_over_pi_values)} theta/pi points ==="
        )
        results[operation_error_rate] = run_logical_fidelity_sweep(
            theta_over_pi_values,
            resource_error_rate=resource_error_rate,
            operation_error_rate=operation_error_rate,
            projection_error_rate=projection_error_rate,
            readout_error_rate=readout_error_rate,
            bell_raw_attempts=bell_raw_attempts,
            pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
            executor=executor,
            bell_backend=bell_backend,
            coherence_backend=coherence_backend,
            flammia_liu_total_raw_copies=flammia_liu_total_raw_copies,
            flammia_liu_backend=flammia_liu_backend,
            seed=seed,
        )
        group_elapsed = time.perf_counter() - group_start
        print(
            f"=== operation noise p={operation_error_rate}, "
            f"projection noise p={projection_error_rate}, "
            f"readout error p={readout_error_rate}: "
            f"done, elapsed={group_elapsed:.2f}s ==="
        )
    return results


def run_logical_fidelity_noise_sweep(
    theta_over_pi_values: Sequence[float] | np.ndarray,
    *,
    operation_error_rates: Sequence[float] = OPERATION_ERROR_RATES,
    projection_error_rates: Sequence[float] = PROJECTION_ERROR_RATES,
    readout_error_rate: float = READOUT_ERROR_RATE,
    resource_error_rate: float = RESOURCE_ERROR_RATE,
    bell_raw_attempts: int = BELL_SHOTS,
    pauli_raw_attempts_per_basis: int = PAULI_SHOTS_PER_BASIS,
    executor: _ChunkExecutor | None = None,
    bell_backend: str = SIMULATION_BACKEND,
    coherence_backend: str = COHERENCE_SIMULATION_BACKEND,
    flammia_liu_total_raw_copies: int | None = None,
    flammia_liu_backend: str = DFE_SIMULATION_BACKEND,
    seed: int | None = RUST_RANDOM_SEED,
) -> dict[tuple[float, float], LogicalFidelitySweepResult]:
    """Run every configured operation-noise and projection-noise combination."""
    results: dict[tuple[float, float], LogicalFidelitySweepResult] = {}
    for projection_error_rate in projection_error_rates:
        operation_results = run_logical_fidelity_operation_sweep(
            theta_over_pi_values,
            operation_error_rates=operation_error_rates,
            projection_error_rate=projection_error_rate,
            readout_error_rate=readout_error_rate,
            resource_error_rate=resource_error_rate,
            bell_raw_attempts=bell_raw_attempts,
            pauli_raw_attempts_per_basis=pauli_raw_attempts_per_basis,
            executor=executor,
            bell_backend=bell_backend,
            coherence_backend=coherence_backend,
            flammia_liu_total_raw_copies=flammia_liu_total_raw_copies,
            flammia_liu_backend=flammia_liu_backend,
            seed=seed,
        )
        for operation_error_rate, result in operation_results.items():
            results[(projection_error_rate, operation_error_rate)] = result
    return results


def _save_multi_rate_sweep_plot(
    theta_over_pi: np.ndarray,
    series_by_operation_rate: dict[float, tuple[np.ndarray, np.ndarray]],
    theory: np.ndarray | None,
    output_path: str | Path,
    *,
    title: str,
    ylabel: str,
    comparison_series_by_operation_rate: dict[float, tuple[np.ndarray, np.ndarray]] | None = None,
    primary_series_name: str | None = None,
    comparison_series_name: str | None = None,
    copies_per_primary_point: int | None = None,
    copies_per_comparison_point: int | None = None,
) -> Path:
    """Plot one estimated-with-error-bars metric per operation_error_rate, plus one theory line.

    The theory line only models resource noise (not circuit-level operation noise), so it is
    drawn once (for the p=0.0 series) rather than once per operation_error_rate.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(7.5, 4.8))
    primary_color = "tab:blue"
    comparison_color = "tab:orange"
    for operation_error_rate in sorted(series_by_operation_rate):
        estimated, standard_errors = series_by_operation_rate[operation_error_rate]
        if primary_series_name is None:
            primary_label = f"operation noise $p={operation_error_rate}$ ($\\pm1$ s.e.)"
        else:
            primary_label = f"{primary_series_name}, operation noise $p={operation_error_rate}$"
            if copies_per_primary_point is not None:
                primary_label += f" (N={copies_per_primary_point:,})"
            primary_label += " ($\\pm1$ s.e.)"
        axis.errorbar(
            theta_over_pi,
            estimated,
            yerr=standard_errors,
            fmt="o-",
            color=primary_color,
            capsize=4,
            label=primary_label,
        )
        if comparison_series_by_operation_rate is not None:
            comparison, comparison_errors = comparison_series_by_operation_rate[
                operation_error_rate
            ]
            comparison_label = (
                "Comparison" if comparison_series_name is None else comparison_series_name
            )
            comparison_label += f", operation noise $p={operation_error_rate}$"
            if copies_per_comparison_point is not None:
                comparison_label += f" (N={copies_per_comparison_point:,})"
            comparison_label += " ($\\pm1$ s.e.)"
            axis.errorbar(
                theta_over_pi,
                comparison,
                yerr=comparison_errors,
                fmt="s--",
                color=comparison_color,
                capsize=4,
                label=comparison_label,
            )
    if theory is not None:
        axis.plot(
            theta_over_pi, theory, "--", color="black", label="Theory ($p=0$, resource noise only)"
        )
    axis.set_xlabel(r"$\theta/\pi$")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.set_xticks(theta_over_pi)
    axis.grid(alpha=0.3)
    _place_legend_inside_upper_right(axis)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    return path


def _place_legend_inside_upper_right(axis) -> None:
    """Place the legend inside the upper-right corner without covering plotted data."""
    handles, labels = axis.get_legend_handles_labels()
    if not handles:
        return
    lower, upper = axis.get_ylim()
    span = upper - lower
    if not np.isfinite(span) or span <= 0:
        span = 1.0
    reserved_fraction = min(0.40, 0.12 + 0.055 * len(labels))
    axis.set_ylim(lower, lower + span / (1.0 - reserved_fraction))
    axis.legend(loc="upper right", borderaxespad=0.8)


def _timestamped_logical_output_dir() -> Path:
    """Create and return an output directory for one logical simulation run."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path("src/simulations/outputs") / f"logical_ver4_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def run_logical_fidelity_sweep_demo(
    theta_over_pi_values: Sequence[float] = THETA_OVER_PI_VALUES,
    output_dir: str | Path | None = None,
) -> dict[tuple[float, float], LogicalFidelitySweepResult]:
    """Run all configured noise combinations and save three plots for each combination.

    Separate figures keep noise combinations with different infidelity scales readable.
    """
    theta_axis = np.asarray(theta_over_pi_values, dtype=float)
    results_by_noise_rates = run_logical_fidelity_noise_sweep(theta_axis)
    theory_source = next(iter(results_by_noise_rates.values()), None)

    output_dir = _timestamped_logical_output_dir() if output_dir is None else Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Saving logical outputs under {output_dir}")
    base_suffix = (
        f"d{DISTANCE}_pos-{PERTURBED_POSITION}_bell-{BELL_SHOTS}_pauli-{PAULI_SHOTS_PER_BASIS}_"
        f"projection-rounds-{PROJECTION_ROUNDS}"
    )
    proposed_copies_per_point = (2 * BELL_SHOTS) + (len(PAULI_BASES) * PAULI_SHOTS_PER_BASIS)

    for projection_error_rate, operation_error_rate in sorted(results_by_noise_rates):
        result = results_by_noise_rates[(projection_error_rate, operation_error_rate)]
        suffix = (
            f"{base_suffix}_projection-{projection_error_rate}_readout-{READOUT_ERROR_RATE}_"
            f"operation-{operation_error_rate}"
        )

        bell_path = _save_multi_rate_sweep_plot(
            theta_axis,
            {operation_error_rate: (result.bell_d_hat, result.bell_d_standard_errors)},
            None if theory_source is None else theory_source.bell_d_theory,
            output_dir / f"logical_ver4_bell_d_{suffix}.pdf",
            title=(
                f"Logical Bell result ($d={DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={RESOURCE_ERROR_RATE}$, projection noise "
                f"$p={projection_error_rate}$)"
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
            output_dir / f"logical_ver4_coherence_c2_{suffix}.pdf",
            title=(
                f"Logical coherence ($d={DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={RESOURCE_ERROR_RATE}$, projection noise "
                f"$p={projection_error_rate}$)"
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
            output_dir / f"logical_ver4_fidelity_flammia_liu_{suffix}.pdf",
            title=(
                f"Logical fidelity ($d={DISTANCE}$, resource prep. error "
                f"$p_{{\\mathrm{{prep.}}}}={RESOURCE_ERROR_RATE}$, projection noise "
                f"$p={projection_error_rate}$)"
            ),
            ylabel="Infidelity",
            comparison_series_by_operation_rate={
                operation_error_rate: (
                    result.flammia_liu_estimated_infidelities,
                    result.flammia_liu_infidelity_standard_errors,
                )
            },
            primary_series_name="Proposed protocol",
            comparison_series_name="Flammia-Liu DFE",
            copies_per_primary_point=proposed_copies_per_point,
            copies_per_comparison_point=proposed_copies_per_point,
        )

        rate_label = (
            f"operation noise p={operation_error_rate}, projection noise p={projection_error_rate}"
        )
        print(f"[{rate_label}] saved Bell plot={bell_path}")
        print(f"[{rate_label}] saved coherence plot={coherence_path}")
        print(f"[{rate_label}] saved combined fidelity plot={fidelity_path}")

    return results_by_noise_rates


def main() -> None:
    """Run the logical Bell-only/coherence-only/combined-fidelity sweep and save the plots."""
    output_dir = _timestamped_logical_output_dir()
    log_path = output_dir / "logical_ver4_run_log.txt"
    with tee_stdout_to_file(log_path) as saved_log_path:
        print(f"Saving logical log to {saved_log_path}")
        print(f"Projection schedule: {PROJECTION_ROUNDS} complete Katsuda hook-safe rounds")
        total_start = time.perf_counter()
        run_logical_fidelity_sweep_demo(output_dir=output_dir)
        total_elapsed = time.perf_counter() - total_start
        print(f"Total runtime: {total_elapsed:.2f}s ({total_elapsed / 60:.2f} min)")


if __name__ == "__main__":
    main()
