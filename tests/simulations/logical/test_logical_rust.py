import math

import numpy as np
import pytest
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import CNOT, H, RZ, X, Y, Z, DepolarizingNoise

from src.models.surface_code import MultiPatchSurfaceCode, SurfaceCode
from src.models.surface_code_native_ver2 import NativeGateErrorRates
from src.models.surface_code_native_ver2 import SurfaceCode as NativeVer2SurfaceCode
from src.simulations.logical import logical, logical_rust


pytestmark = pytest.mark.skipif(
    not logical_rust.rust_backend_available(),
    reason="Rust logical PoC extension is not built.",
)


def _assert_statevectors_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    """Assert two statevectors agree to floating-point precision."""
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=2.0e-12)


def _qulacs_projection_zero_branch(
    alpha: float,
    z_error_mask: int,
) -> tuple[float, np.ndarray]:
    """Compute the all-zero projection branch with Qulacs and explicit collapse."""
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    state = QuantumState(patch.n_qubit())
    state.load(logical_rust.prepared_patch_vector())  # type: ignore[call-overload]  # qulacs's stub omits the ndarray overload of QuantumState.load

    for qubit in range(3):
        RZ(qubit, -2.0 * alpha).update_quantum_state(state)
    for qubit in range(3):
        if z_error_mask & (1 << qubit):
            Z(qubit).update_quantum_state(state)

    branch_probability = 1.0
    stabilizer_groups = [
        (patch._get_Bp_position(), True),
        (patch._get_As_position(), False),
    ]
    for positions, x_type in stabilizer_groups:
        for stabilizer in positions:
            circuit = QuantumCircuit(patch.n_qubit())
            if x_type:
                circuit.add_H_gate(9)
            for data_qubit in stabilizer:
                if x_type:
                    circuit.add_CNOT_gate(9, data_qubit)
                else:
                    circuit.add_CNOT_gate(data_qubit, 9)
            if x_type:
                circuit.add_H_gate(9)
            circuit.update_quantum_state(state)

            vector = np.array(state.get_vector(), copy=True)
            probability_zero = float(
                sum(
                    abs(amplitude) ** 2
                    for index, amplitude in enumerate(vector)
                    if index & (1 << 9) == 0
                )
            )
            branch_probability *= probability_zero
            vector[[index for index in range(vector.size) if index & (1 << 9)]] = 0.0
            vector /= math.sqrt(probability_zero)
            state.load(vector)  # type: ignore[call-overload]  # qulacs's stub omits the ndarray overload of QuantumState.load

    return branch_probability, state.get_vector()


def _wilson_interval(successes: int, trials: int, z_score: float = 4.0) -> tuple[float, float]:
    """Return a conservative Wilson interval for a binomial proportion."""
    if trials == 0:
        return 0.0, 1.0
    proportion = successes / trials
    denominator = 1.0 + (z_score**2 / trials)
    center = (proportion + (z_score**2 / (2.0 * trials))) / denominator
    radius = (
        z_score
        * math.sqrt((proportion * (1.0 - proportion) / trials) + (z_score**2 / (4.0 * trials**2)))
        / denominator
    )
    return center - radius, center + radius


def _assert_binomial_results_compatible(
    python_successes: int,
    python_trials: int,
    rust_successes: int,
    rust_trials: int,
) -> None:
    """Assert conservative confidence intervals from two backends overlap."""
    python_interval = _wilson_interval(python_successes, python_trials)
    rust_interval = _wilson_interval(rust_successes, rust_trials)
    assert max(python_interval[0], rust_interval[0]) <= min(python_interval[1], rust_interval[1])


def _syndrome_index(results: dict[tuple[int, ...], int], positions: list[list[int]]) -> int:
    """Return the recovery-table index for stabilizer measurement results."""
    return sum(results[tuple(position)] << index for index, position in enumerate(positions))


def _recovery_logical_z_flip(recovery: list[int]) -> int:
    """Return whether an X recovery flips the d=3 logical-Z measurement."""
    return sum(qubit < 3 for qubit in recovery) & 1


def _run_native_ver2_python_chunk(
    theta: float,
    error_rates: NativeGateErrorRates,
    shots: int,
    corrected: bool,
) -> tuple[int, int]:
    """Run a small Python/Qulacs native-ver2 d=3 reference chunk."""
    patch = NativeVer2SurfaceCode(d=3)
    x_recovery_table, _ = logical_rust.recovery_tables()
    valid = 0
    errors = 0
    for _ in range(shots):
        state = QuantumState(patch.n_qubit())
        state.set_zero_state()
        patch.prepare_logical_zero_by_circuit(state, p=error_rates)
        patch.apply_logical_x_rotation(state, theta, p=error_rates)
        bp_results = patch.measure_stabilizers(state, "Bp", patch.d**2, 0, p=error_rates)
        as_results = patch.measure_stabilizers(
            state,
            "As",
            patch.d**2,
            len(bp_results),
            p=error_rates,
        )
        actual_flip = patch.measure_logical_z(state)
        if corrected:
            recovery = x_recovery_table[_syndrome_index(as_results, patch._get_As_position())]
            predicted_flip = _recovery_logical_z_flip(recovery)
            valid += 1
            errors += actual_flip ^ predicted_flip
        elif all(bit == 0 for bit in bp_results.values()) and all(bit == 0 for bit in as_results.values()):
            valid += 1
            errors += actual_flip
    return valid, errors


def test_rust_primitive_gate_sequence_matches_qulacs() -> None:
    """Verify Rust H/CNOT/X/Y/Z/RZ primitives reproduce Qulacs state evolution."""
    rng = np.random.default_rng(12345)
    vector = rng.normal(size=1024) + 1j * rng.normal(size=1024)
    vector /= np.linalg.norm(vector)

    state = QuantumState(10)
    state.load(vector)  # type: ignore[call-overload]  # qulacs's stub omits the ndarray overload of QuantumState.load
    for gate in [H(0), CNOT(0, 4), X(2), Y(6), Z(8), RZ(1, 0.37)]:
        gate.update_quantum_state(state)

    _assert_statevectors_equal(logical_rust.debug_apply_gates(vector), state.get_vector())


def test_rust_native_ver2_prepare_zero_d3_matches_qulacs() -> None:
    """Verify Rust CPU native-ver2 d=3 preparation matches Python/Qulacs."""
    surface_code = NativeVer2SurfaceCode(d=3)
    reference = QuantumState(surface_code.n_qubit())
    reference.set_zero_state()
    surface_code.prepare_logical_zero_by_circuit(reference, p=0.0)

    rust_state = logical_rust.debug_native_ver2_prepare_zero_d3()
    overlap = np.vdot(reference.get_vector(), rust_state)

    assert abs(overlap) == pytest.approx(1.0, abs=1.0e-12)


def test_rust_native_ver2_prepare_zero_benchmark_runs() -> None:
    """Verify the Rust CPU native-ver2 benchmark entry point executes."""
    assert logical_rust.benchmark_native_ver2_prepare_zero_d3(2) >= 0.0


def test_rust_native_ver2_d3_chunk_is_deterministic_without_noise() -> None:
    """Verify the full Rust CPU native-ver2 d=3 shot loop is deterministic when noiseless."""
    projected_valid, projected_errors = logical_rust.run_native_ver2_d3_chunk(
        theta=0.0,
        global_xy_error_rate=0.0,
        local_z_error_rate=0.0,
        local_cz_error_rate=0.0,
        shots=20,
        seed=1234,
        corrected=False,
    )
    corrected_valid, corrected_errors = logical_rust.run_native_ver2_d3_chunk(
        theta=0.0,
        global_xy_error_rate=0.0,
        local_z_error_rate=0.0,
        local_cz_error_rate=0.0,
        shots=20,
        seed=1234,
        corrected=True,
    )

    assert (projected_valid, projected_errors) == (14, 0)
    assert (corrected_valid, corrected_errors) == (20, 0)


def test_rust_and_python_native_ver2_statistics_are_compatible() -> None:
    """Verify full native-ver2 Python and Rust shot loops agree statistically."""
    shots = 30
    theta = 0.04
    error_rates = NativeGateErrorRates(global_xy=0.001, local_z=0.001, local_cz=0.001)
    python_valid, python_errors = _run_native_ver2_python_chunk(
        theta=theta,
        error_rates=error_rates,
        shots=shots,
        corrected=False,
    )
    rust_valid, rust_errors = logical_rust.run_native_ver2_d3_chunk(
        theta=theta,
        global_xy_error_rate=error_rates.global_xy,
        local_z_error_rate=error_rates.local_z,
        local_cz_error_rate=error_rates.local_cz,
        shots=shots,
        seed=24680,
        corrected=False,
    )

    _assert_binomial_results_compatible(python_valid, shots, rust_valid, shots)
    _assert_binomial_results_compatible(python_errors, python_valid, rust_errors, rust_valid)


@pytest.mark.parametrize("z_error_mask", [0b000, 0b001, 0b101, 0b111])
def test_rust_path_rotation_matches_qulacs(z_error_mask: int) -> None:
    """Verify Rust path rotation and forced Z-error masks reproduce Qulacs."""
    alpha = 0.23
    state = QuantumState(10)
    state.load(logical_rust.prepared_patch_vector())  # type: ignore[call-overload]  # qulacs's stub omits the ndarray overload of QuantumState.load
    for qubit in range(3):
        RZ(qubit, -2.0 * alpha).update_quantum_state(state)
    for qubit in range(3):
        if z_error_mask & (1 << qubit):
            Z(qubit).update_quantum_state(state)

    _assert_statevectors_equal(
        logical_rust.debug_rotate_patch(alpha, z_error_mask),
        state.get_vector(),
    )


def test_rust_measurement_probability_matches_statevector_sum() -> None:
    """Verify Rust computational-basis probability agrees with direct summation."""
    rng = np.random.default_rng(54321)
    vector = rng.normal(size=1024) + 1j * rng.normal(size=1024)
    vector /= np.linalg.norm(vector)
    expected = sum(abs(vector[index]) ** 2 for index in range(1024) if index & (1 << 4))

    assert logical_rust.debug_measurement_probability_one(vector, 4) == pytest.approx(
        expected, rel=1.0e-12, abs=1.0e-12
    )


@pytest.mark.parametrize("z_error_mask", [0b000, 0b101, 0b111])
def test_rust_projection_zero_branch_matches_qulacs(z_error_mask: int) -> None:
    """Verify Rust projection probability and branch state reproduce Qulacs."""
    alpha = 0.23
    expected_probability, expected_state = _qulacs_projection_zero_branch(alpha, z_error_mask)
    rust_probability, rust_state = logical_rust.debug_projection_zero_branch(alpha, z_error_mask)

    assert rust_probability == pytest.approx(expected_probability, rel=1.0e-12, abs=2.0e-12)
    _assert_statevectors_equal(rust_state, expected_state)


def test_rust_recovery_tables_match_python_backend() -> None:
    """Verify every Rust recovery lookup entry matches the Python MWPM decoder."""
    multi = MultiPatchSurfaceCode(d=3, noise_model=DepolarizingNoise, n_patches=2)
    rust_x_table, rust_z_table = logical_rust.recovery_tables()

    for stabilizer_type, rust_table in [("As", rust_x_table), ("Bp", rust_z_table)]:
        matching = logical._get_recovery_matching(multi, stabilizer_type)
        for syndrome_index, rust_recovery in enumerate(rust_table):
            syndrome = [(syndrome_index >> bit_index) & 1 for bit_index in range(4)]
            correction = matching.decode(syndrome)
            expected = [
                local_qubit for local_qubit, bit in enumerate(correction[:9]) if int(bit) & 1
            ]
            assert rust_recovery == expected


def test_rust_chunk_is_reproducible_and_counts_are_nested() -> None:
    """Verify seeded Rust chunks are reproducible and preserve acceptance nesting."""
    alpha = logical._target_theta_to_physical_alpha(0.03, path_length=3)
    first = logical_rust.run_rust_chunk(alpha, 0.05, 0.05, 20, 24680, 1)
    second = logical_rust.run_rust_chunk(alpha, 0.05, 0.05, 20, 24680, 1)

    assert first == second
    projection_count, target_count, x_minus_count = first
    assert 0 <= x_minus_count <= target_count <= projection_count <= 20


def test_rust_chunk_forwards_projection_noise_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pass distinct projection, operation, and readout rates to the native Bell kernel."""
    received_arguments = []

    class FakeNativeBackend:
        """Record the positional arguments supplied to the compiled entry point."""

        def run_chunk(self, *args):
            """Return empty counts after recording one native call."""
            received_arguments.append(args)
            return 0, 0, 0

    monkeypatch.setattr(logical_rust, "_logical_rust", FakeNativeBackend())
    logical_rust.run_rust_chunk(
        alpha=0.03,
        resource_error_rate=0.005,
        operation_error_rate=0.007,
        projection_error_rate=0.011,
        readout_error_rate=0.013,
        shots=2,
        seed=1234,
        qec_cycle_period=1,
        threads=1,
    )

    native_arguments = received_arguments[0]
    assert native_arguments[2:6] == pytest.approx((0.005, 0.011, 0.007, 0.013))


def test_rust_repeated_bell_runs_frame_based_qec_without_noise() -> None:
    """Keep every noiseless Bell history and never report a singlet for identical patches."""
    counts = logical_rust.run_rust_repeated_bell_chunk(
        alpha=0.0,
        resource_error_rate=0.0,
        operation_error_rate=0.0,
        shots=10,
        seed=86420,
        threads=2,
        parity_rounds=2,
        qec_cycles_per_parity=3,
    )

    assert counts == (10, 10, 0)


def test_run_protocol_rust_backend_matches_chunk_counts() -> None:
    """Verify run_protocol converts seeded Rust aggregate counts into public rates."""
    theta = 0.03
    shots = 20
    seed = 97531
    alpha = logical._target_theta_to_physical_alpha(theta, path_length=3)
    projection_count, target_count, x_minus_count = logical_rust.run_rust_chunk(
        alpha,
        0.05,
        0.05,
        shots,
        seed,
        logical.QEC_CYCLE_PERIOD,
        logical.RUST_WORKER_THREADS,
        readout_error_rate=logical.READOUT_ERROR_RATE,
        projection_error_rate=logical.PROJECTION_ERROR_RATE,
    )

    x_rate, target_rate, projection_rate = logical.run_protocol(
        theta=theta,
        p=0.05,
        n_iter=shots,
        operation_error_rate=0.05,
        backend="rust",
        seed=seed,
    )

    assert projection_rate == pytest.approx(projection_count / shots)
    assert target_rate == pytest.approx(target_count / shots)
    if target_count == 0:
        assert np.isnan(x_rate)
    else:
        assert x_rate == pytest.approx(x_minus_count / target_count)


def test_rust_and_python_end_to_end_statistics_are_compatible() -> None:
    """Verify Python and Rust output distributions overlap at conservative confidence."""
    theta = 0.03
    resource_error_rate = 0.05
    operation_error_rate = 0.05
    shots = 100
    python_counts = logical._run_chunk_worker(
        (
            theta,
            resource_error_rate,
            operation_error_rate,
            operation_error_rate,
            operation_error_rate,
            shots,
        )
    )
    alpha = logical._target_theta_to_physical_alpha(theta, path_length=3)
    rust_counts = logical_rust.run_rust_chunk(
        alpha,
        resource_error_rate,
        operation_error_rate,
        shots,
        13579,
        logical.QEC_CYCLE_PERIOD,
    )

    _assert_binomial_results_compatible(python_counts[0], shots, rust_counts[0], shots)
    _assert_binomial_results_compatible(python_counts[1], shots, rust_counts[1], shots)
    _assert_binomial_results_compatible(
        python_counts[2], python_counts[1], rust_counts[2], rust_counts[1]
    )
