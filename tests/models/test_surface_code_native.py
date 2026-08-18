from qulacs import QuantumState
from qulacs.gate import DepolarizingNoise, X

from src.models.surface_code_native import (
    MultiPatchSurfaceCode,
    NativeGateErrorRates,
    SurfaceCode,
)


def test_native_surface_code_accepts_gate_dependent_error_rates() -> None:
    """Verify native surface code accepts per-native-gate error rates."""
    rates = NativeGateErrorRates(global_xy=0.001, local_z=0.002, local_cz=0.003)
    surface_code = SurfaceCode(d=3, error_rates=rates)
    positional_surface_code = SurfaceCode(d=3, noise_model=rates)

    assert surface_code.native_error_rates == rates
    assert positional_surface_code.native_error_rates == rates


def test_native_logical_zero_by_circuit_is_deterministic_without_noise() -> None:
    """Verify native logical-zero circuit preparation is deterministic without noise."""
    surface_code = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    state = QuantumState(surface_code.n_qubit())
    state.set_zero_state()

    prep_bp = surface_code.prepare_logical_zero_by_circuit(state, p=0.0)
    logical_z_parity, _ = surface_code.measure_logical_z_destructive(state, reg_offset=32)

    assert all(value == 0 for value in prep_bp.values())
    assert logical_z_parity == 0


def test_native_logical_plus_by_circuit_is_deterministic_without_noise() -> None:
    """Verify native logical-plus circuit preparation is deterministic without noise."""
    surface_code = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    state = QuantumState(surface_code.n_qubit())
    state.set_zero_state()

    surface_code.prepare_logical_plus_by_circuit(state, p=0.0)
    logical_x_parity, _ = surface_code.measure_logical_x_destructive(state, reg_offset=64)

    assert logical_x_parity == 0


def test_native_logical_hadamard_maps_zero_to_plus_without_noise() -> None:
    """Verify native logical H maps logical zero to logical plus without noise."""
    surface_code = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    state = QuantumState(surface_code.n_qubit())
    state.set_zero_state()

    surface_code.prepare_logical_zero_by_circuit(state, p=0.0)
    surface_code.apply_logical_hadamard(state, p=0.0, rotation_direction="clockwise")
    logical_x_parity, _ = surface_code.measure_logical_x_destructive(state, reg_offset=32)

    assert logical_x_parity == 0


def test_native_two_patch_transversal_cnot_maps_control_x_to_target_x() -> None:
    """Verify native transversal CNOT propagates control X to target X."""
    multi = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=2)
    state = QuantumState(multi.n_qubit())
    state.set_zero_state()

    control_idx = multi.patch_offset(0)
    target_idx = multi.patch_offset(1)
    X(control_idx).update_quantum_state(state)

    multi.apply_transversal_CNOT(state, control_patch=0, target_patch=1, p=0.0)

    sample = state.sampling(1)[0]
    assert ((sample >> control_idx) & 1) == 1
    assert ((sample >> target_idx) & 1) == 1
