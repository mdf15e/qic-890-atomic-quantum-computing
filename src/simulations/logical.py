import os
import time
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import DepolarizingNoise, RZ

from src.models.surface_code import MultiPatchSurfaceCode


# ==========================================
# Global configurations
# ==========================================
DISTANCE: int = 3
ITERATIONS: int = 1000
PERTURBED_POSITION: str = "logical_path"  # "logical_path" or "entire_system"
CHUNK_SIZE: int = 100

# Postselect on target logical-Z measurement bit from `measure_logical_z`.
# Allowed values: 0 or 1.
POSTSELECT_TARGET_Z_BIT: int = 1


def _build_logical_rotation_with_noise_circuit(
    multi: MultiPatchSurfaceCode,
    patch_idx: int,
    theta: float,
    p: float=0.0,
) -> QuantumCircuit:
    """
    Build circuit for logical-path rotation:
    product over path qubits of exp(i*theta*Z) implemented as RZ(-2*theta),
    with depolarizing noise only after this rotation.
    """
    offset = multi.patch_offset(patch_idx)
    d = multi.d

    if PERTURBED_POSITION not in ("logical_path", "entire_system"):
        raise ValueError("PERTURBED_POSITION must be 'logical_path' or 'entire_system'.")

    circuit = QuantumCircuit(multi.n_qubit())
    rz_angle = -2 * theta
    rotate_all = PERTURBED_POSITION == "entire_system"

    for local_idx in range(d**2):
        q_idx = offset + local_idx
        if rotate_all or (local_idx % d == 0):
            circuit.add_gate(RZ(q_idx, rz_angle))
        if p > 0:
            circuit.add_gate(DepolarizingNoise(q_idx, p))

    return circuit


def _project_patch_to_code_space(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    patch_idx: int,
) -> bool:
    """
    Project one patch onto the ground-state/code subspace by post-selecting
    all measured stabilizers to +1 (parity bit 0).
    """
    patch = multi.patch(patch_idx)
    ancilla_idx = multi.ancilla_index(patch_idx)
    offset = multi.patch_offset(patch_idx)

    bp = patch.measure_stabilizers(
        state,
        stabs_type="Bp",
        ancilla_idx=ancilla_idx,
        reg_offset=0,
        p=0.0,
        qubit_offset=offset,
        circuit_n_qubit=multi.n_qubit(),
    )
    as_ = patch.measure_stabilizers(
        state,
        stabs_type="As",
        ancilla_idx=ancilla_idx,
        reg_offset=len(bp),
        p=0.0,
        qubit_offset=offset,
        circuit_n_qubit=multi.n_qubit(),
    )
    return all(v == 0 for v in bp.values()) and all(v == 0 for v in as_.values())


def run_single_trial(theta: float, p: float) -> tuple[bool, bool, int]:
    """
    Run one shot of the simplified logical-level protocol.
    Returns:
    - projection_accepted: whether the code-space projection step succeeded
    - target_postselected: whether target logical-Z bit matches POSTSELECT_TARGET_Z_BIT
    - control_x_parity: logical X parity on control (valid only if target_postselected)
    """
    multi = MultiPatchSurfaceCode(d=DISTANCE, noise_model=DepolarizingNoise, n_patches=2)
    state = QuantumState(multi.n_qubit())
    state.set_zero_state()

    for patch_idx in (0, 1):
        patch = multi.patch(patch_idx)
        patch.prepare_logical_plus_by_circuit(
            state,
            p=0.0,
            qubit_offset=multi.patch_offset(patch_idx),
            circuit_n_qubit=multi.n_qubit(),
        )

    # Universal protocol for any p:
    # rotation -> noise -> stabilizer-measurement projection.
    _build_logical_rotation_with_noise_circuit(
        multi, patch_idx=0, theta=theta, p=p
    ).update_quantum_state(state)
    _build_logical_rotation_with_noise_circuit(
        multi, patch_idx=1, theta=theta, p=p
    ).update_quantum_state(state)

    # Project both patches back to the logical/code subspace.
    projection_accepted = _project_patch_to_code_space(multi, state, patch_idx=0) and \
        _project_patch_to_code_space(multi, state, patch_idx=1)
    if not projection_accepted:
        return False, False, 0

    # Logical CNOT is Clifford, so run noiseless.
    multi.apply_transversal_CNOT(state, control_patch=0, target_patch=1, p=0.0)

    # Destructive postselection on target logical Z.
    # Use disjoint classical-register regions for two logical measurements.
    target_patch = multi.patch(1)
    target_z_parity = target_patch.measure_logical_z_destructive(
        state,
        reg_offset=0,
        qubit_offset=multi.patch_offset(1),
    )
    target_postselected = target_z_parity == POSTSELECT_TARGET_Z_BIT
    if not target_postselected:
        return projection_accepted, False, 0

    # Final H on control is absorbed into destructive logical-X measurement.
    control_patch = multi.patch(0)
    control_x_parity = control_patch.measure_logical_x_destructive(
        state,
        reg_offset=64,
        qubit_offset=multi.patch_offset(0),
    )
    return projection_accepted, True, control_x_parity


def _run_single_trial_with_context(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    prepared_state: QuantumState,
    rotation_circuit_control: QuantumCircuit,
    rotation_circuit_target: QuantumCircuit,
) -> tuple[bool, bool, int]:
    """Run one trial using prebuilt objects to reduce per-shot overhead."""
    state.load(prepared_state)

    rotation_circuit_control.update_quantum_state(state)
    rotation_circuit_target.update_quantum_state(state)

    projection_accepted = _project_patch_to_code_space(multi, state, patch_idx=0) and \
        _project_patch_to_code_space(multi, state, patch_idx=1)
    if not projection_accepted:
        return False, False, 0

    multi.apply_transversal_CNOT(state, control_patch=0, target_patch=1, p=0.0)

    target_patch = multi.patch(1)
    target_z_parity = target_patch.measure_logical_z_destructive(
        state,
        reg_offset=0,
        qubit_offset=multi.patch_offset(1),
    )
    target_postselected = target_z_parity == POSTSELECT_TARGET_Z_BIT
    if not target_postselected:
        return True, False, 0

    control_patch = multi.patch(0)
    control_x_parity = control_patch.measure_logical_x_destructive(
        state,
        reg_offset=64,
        qubit_offset=multi.patch_offset(0),
    )
    return True, True, control_x_parity


def _run_chunk_worker(args: tuple[float, float, int]) -> tuple[int, int, int]:
    """
    Worker wrapper: run a chunk of trials and return aggregated counts:
    (projection_accepted_count, target_z_postselected_count, x_plus_count).
    """
    theta, p, chunk_iter = args
    projection_accepted_count = 0
    target_z_postselected_count = 0
    x_plus_count = 0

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

    rotation_circuit_control = _build_logical_rotation_with_noise_circuit(
        multi, patch_idx=0, theta=theta, p=p
    )
    rotation_circuit_target = _build_logical_rotation_with_noise_circuit(
        multi, patch_idx=1, theta=theta, p=p
    )

    state = QuantumState(multi.n_qubit())
    for _ in range(chunk_iter):
        projection_accepted, target_postselected, control_x_parity = _run_single_trial_with_context(
            multi=multi,
            state=state,
            prepared_state=prepared_state,
            rotation_circuit_control=rotation_circuit_control,
            rotation_circuit_target=rotation_circuit_target,
        )
        if projection_accepted:
            projection_accepted_count += 1
        if target_postselected:
            target_z_postselected_count += 1
            if control_x_parity == 0:
                x_plus_count += 1

    return projection_accepted_count, target_z_postselected_count, x_plus_count


def run_protocol(
    theta: float,
    p: float,
    n_iter: int = ITERATIONS,
    executor: ProcessPoolExecutor | None = None,
) -> tuple[float, float]:
    """
    Returns:
    - acceptance: P(control logical X = +1 | target logical Z bit = POSTSELECT_TARGET_Z_BIT)
    - projection_pass_rate (diagnostic only; not part of acceptance)
    """
    if n_iter <= 0:
        return 0.0, 0.0

    tasks: list[tuple[float, float, int]] = []
    remaining = n_iter
    while remaining > 0:
        chunk_iter = min(CHUNK_SIZE, remaining)
        tasks.append((theta, p, chunk_iter))
        remaining -= chunk_iter

    owns_executor = executor is None
    if owns_executor:
        executor = ProcessPoolExecutor()

    assert executor is not None
    chunk_results = list(executor.map(_run_chunk_worker, tasks))

    if owns_executor:
        executor.shutdown()

    projection_accepted_count = sum(r[0] for r in chunk_results)
    target_z_postselected_count = sum(r[1] for r in chunk_results)
    x_plus_count = sum(r[2] for r in chunk_results)

    if target_z_postselected_count == 0:
        return 0.0, 0.0
    return x_plus_count / target_z_postselected_count, projection_accepted_count / n_iter


def _display_and_save_plot(total_start: float) -> None:
    plt.xlabel(r"$\theta / \pi$")
    post_label = "-1" if POSTSELECT_TARGET_Z_BIT == 1 else "+1"
    plt.ylabel(rf"$P(X_L=+1 \mid Z_L^{{(target)}}={post_label})$")
    plt.title(
        f"Simplified logical protocol (d={DISTANCE}, iter={ITERATIONS}, pos={PERTURBED_POSITION})"
    )
    plt.grid(True)
    plt.legend()
    plt.tight_layout()

    output_dir = "src/simulations/outputs"
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(
        output_dir,
        f"logical_simplified_d{DISTANCE}_pos-{PERTURBED_POSITION}_iter-{ITERATIONS}.png",
    )
    plt.savefig(save_path)
    print(f"Saved plot: {save_path}")
    total_elapsed = time.perf_counter() - total_start
    print(f"Total runtime: {total_elapsed:.2f}s ({total_elapsed / 60:.2f} min)")
    plt.show()


def main() -> None:
    total_start = time.perf_counter()
    theta_axis = np.linspace(0.01, 0.05, 5)  # theta/pi
    noise_levels = [0.0, 0.001, 0.005, 0.01]

    plt.figure(figsize=(10, 7))

    with ProcessPoolExecutor() as executor:
        for p in noise_levels:
            p_start = time.perf_counter()
            acceptance_probs: list[float] = []
            projection_rates: list[float] = []
            for theta_ratio in theta_axis:
                acceptance, projection_rate = run_protocol(
                    theta=np.pi * theta_ratio,
                    p=p,
                    n_iter=ITERATIONS,
                    executor=executor,
                )
                acceptance_probs.append(acceptance)
                projection_rates.append(projection_rate)
            plt.plot(theta_axis, acceptance_probs, marker="o", markersize=4, label=f"p={p}")
            p_elapsed = time.perf_counter() - p_start
            print(
                f"p={p}: avg projection-pass rate={np.mean(projection_rates):.3f}, "
                f"elapsed={p_elapsed:.2f}s"
            )

    _display_and_save_plot(total_start)


if __name__ == "__main__":
    main()
