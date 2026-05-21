from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import DepolarizingNoise, Measurement, X, Z

from src.models.surface_code import MultiPatchSurfaceCode, SurfaceCode


DISTANCE: int = 3
PHYSICAL_ERROR_RATE: float = 0.01
N_TRIALS: int = 20


def _apply_logical_x_correction(patch: SurfaceCode, state: QuantumState, qubit_offset: int) -> None:
    """Apply logical-X correction on the default left-column path."""
    for local_idx in range(0, patch.d**2, patch.d):
        X(qubit_offset + local_idx).update_quantum_state(state)


def _apply_logical_z_correction(patch: SurfaceCode, state: QuantumState, qubit_offset: int) -> None:
    """Apply logical-Z correction on the default top-row path."""
    for local_idx in range(patch.d):
        Z(qubit_offset + local_idx).update_quantum_state(state)


def _mwpm_correct_patch(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    patch_idx: int,
    meas_noise: float = 0.0,
) -> tuple[int, int]:
    """Measure syndromes, decode with MWPM, and apply logical-frame corrections.

    Returns:
        (predicted_logical_x_flip, predicted_logical_z_flip)
    """
    patch = multi.patch(patch_idx)
    offset = multi.patch_offset(patch_idx)
    ancilla_idx = multi.ancilla_index(patch_idx)

    as_syndrome = patch.measure_stabilizers(
        state,
        stabs_type="As",
        ancilla_idx=ancilla_idx,
        reg_offset=0,
        p=meas_noise,
        qubit_offset=offset,
        circuit_n_qubit=multi.n_qubit(),
    )
    bp_syndrome = patch.measure_stabilizers(
        state,
        stabs_type="Bp",
        ancilla_idx=ancilla_idx,
        reg_offset=len(as_syndrome),
        p=meas_noise,
        qubit_offset=offset,
        circuit_n_qubit=multi.n_qubit(),
    )

    x_flip = patch.decode_x_error(as_syndrome)
    z_flip = patch.decode_z_error(bp_syndrome)

    if x_flip == 1:
        _apply_logical_z_correction(patch, state, offset)
    if z_flip == 1:
        _apply_logical_x_correction(patch, state, offset)

    return x_flip, z_flip


def _mwpm_correct_all_patches(multi: MultiPatchSurfaceCode, state: QuantumState) -> None:
    for patch_idx in range(multi.n_patches):
        _mwpm_correct_patch(multi, state, patch_idx, meas_noise=0.0)


def _measure_logical_xx_undestructive(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
    reg_idx: int = 512,
) -> int:
    """Undestructively measure X1^L X2^L using one ancilla qubit.

    Returns parity bit: 0 for +1 eigenvalue, 1 for -1 eigenvalue.
    """
    ancilla_idx = multi.ancilla_index(0)
    d = multi.d

    circuit = QuantumCircuit(multi.n_qubit())
    circuit.add_H_gate(ancilla_idx)

    for patch_idx in (0, 1):
        offset = multi.patch_offset(patch_idx)
        for local_idx in range(0, d**2, d):
            circuit.add_CNOT_gate(ancilla_idx, offset + local_idx)

    circuit.add_H_gate(ancilla_idx)
    circuit.add_gate(Measurement(ancilla_idx, reg_idx))
    circuit.update_quantum_state(state)

    parity_bit = state.get_classical_value(reg_idx)
    if parity_bit == 1:
        X(ancilla_idx).update_quantum_state(state)
    return parity_bit


def _measure_logical_zz_destructive_with_mwpm(
    multi: MultiPatchSurfaceCode,
    state: QuantumState,
) -> int:
    """Destructively measure Z1^L Z2^L and correct by MWPM (X-error decoder).

    Returns corrected parity bit: 0 for +1 eigenvalue, 1 for -1 eigenvalue.
    """
    patch0 = multi.patch(0)
    patch1 = multi.patch(1)

    z1_raw, as_syn_1 = patch0.measure_logical_z_destructive(
        state,
        reg_offset=0,
        qubit_offset=multi.patch_offset(0),
    )
    z2_raw, as_syn_2 = patch1.measure_logical_z_destructive(
        state,
        reg_offset=64,
        qubit_offset=multi.patch_offset(1),
    )

    z1_corrected = z1_raw ^ patch0.decode_x_error(as_syn_1)
    z2_corrected = z2_raw ^ patch1.decode_x_error(as_syn_2)
    return z1_corrected ^ z2_corrected


def run_single_demo_trial(p: float = PHYSICAL_ERROR_RATE) -> tuple[int, int, bool]:
    """Run one full demo trial and return (xx_eigenvalue, zz_eigenvalue, both_plus_one)."""
    multi = MultiPatchSurfaceCode(d=DISTANCE, noise_model=DepolarizingNoise, n_patches=2)
    state = QuantumState(multi.n_qubit())
    state.set_zero_state()

    # 1) Logical |0_L> preparation on both patches + MWPM correction.
    for patch_idx in (0, 1):
        patch = multi.patch(patch_idx)
        patch.prepare_logical_zero_by_circuit(
            state,
            p=p,
            qubit_offset=multi.patch_offset(patch_idx),
            circuit_n_qubit=multi.n_qubit(),
        )
    _mwpm_correct_all_patches(multi, state)

    # 2) Logical H on first patch + MWPM correction.
    multi.patch(0).apply_logical_hadamard(
        state,
        p=p,
        qubit_offset=multi.patch_offset(0),
        circuit_n_qubit=multi.n_qubit(),
        rotation_direction="clockwise",
    )
    _mwpm_correct_all_patches(multi, state)

    # 3) Logical CNOT (control: patch 0, target: patch 1) + MWPM correction.
    multi.apply_transversal_CNOT(state, control_patch=0, target_patch=1, p=p)
    _mwpm_correct_all_patches(multi, state)

    # 4) Undestructive measurement of X1^L X2^L.
    xx_parity = _measure_logical_xx_undestructive(multi, state)

    # 5) Destructive measurement of Z1^L Z2^L + MWPM correction.
    zz_parity_corrected = _measure_logical_zz_destructive_with_mwpm(multi, state)

    xx_eigenvalue = 1 if xx_parity == 0 else -1
    zz_eigenvalue = 1 if zz_parity_corrected == 0 else -1
    both_plus_one = (xx_eigenvalue == 1) and (zz_eigenvalue == 1)

    return xx_eigenvalue, zz_eigenvalue, both_plus_one


def main() -> None:
    both_plus_one_count = 0

    print(f"d={DISTANCE}, p={PHYSICAL_ERROR_RATE}, trials={N_TRIALS}")
    print("trial | X1^L X2^L | Z1^L Z2^L | both==+1")
    print("------|-----------|-----------|---------")

    for trial_idx in range(1, N_TRIALS + 1):
        xx_eigenvalue, zz_eigenvalue, both_plus_one = run_single_demo_trial(PHYSICAL_ERROR_RATE)
        both_plus_one_count += int(both_plus_one)
        print(
            f"{trial_idx:>5} | {xx_eigenvalue:>9} | {zz_eigenvalue:>9} | "
            f"{'True' if both_plus_one else 'False'}"
        )

    print(
        f"multi-trial summary: both==+1 count = {both_plus_one_count}/{N_TRIALS} "
        f"({both_plus_one_count / N_TRIALS:.3f})"
    )


if __name__ == "__main__":
    main()
