from typing import Any

import numpy as np
import pytest
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import DepolarizingNoise

from src.models.surface_code import SurfaceCode
from src.simulations.logical import logical, logical_rust


pytestmark = pytest.mark.skipif(
    not logical_rust.metal_backend_available(),
    reason="Apple Metal logical backend is unavailable.",
)


def test_metal_device_is_reported() -> None:
    """Verify the Metal backend exposes the selected Apple GPU."""
    assert logical_rust.metal_device_name()


def test_metal_primitive_gate_sequence_matches_cpu_rust() -> None:
    """Verify Metal primitive gates reproduce the CPU Rust state evolution."""
    rng = np.random.default_rng(12345)
    vector = rng.normal(size=1024) + 1j * rng.normal(size=1024)
    vector /= np.linalg.norm(vector)

    expected = logical_rust.debug_apply_gates(vector)
    actual = logical_rust.debug_metal_apply_gates(vector)

    np.testing.assert_allclose(actual, expected, rtol=2.0e-6, atol=2.0e-8)


def test_metal_measurement_probability_matches_cpu_rust() -> None:
    """Verify Metal probability reduction agrees with the CPU Rust reduction."""
    rng = np.random.default_rng(54321)
    vector = rng.normal(size=1024) + 1j * rng.normal(size=1024)
    vector /= np.linalg.norm(vector)

    expected = logical_rust.debug_measurement_probability_one(vector, 4)
    actual = logical_rust.debug_metal_measurement_probability_one(vector, 4)

    assert actual == pytest.approx(expected, rel=2.0e-6, abs=2.0e-7)


def test_metal_tensor_product_matches_numpy() -> None:
    """Verify Metal constructs the two-patch state with the expected qubit order."""
    patch = logical_rust.prepared_patch_vector()
    expected = np.kron(patch, patch)
    actual = logical_rust.debug_metal_tensor_patches(patch, patch)

    np.testing.assert_allclose(actual, expected, rtol=2.0e-6, atol=2.0e-8)


@pytest.mark.parametrize("x_type", [False, True])
@pytest.mark.parametrize("stabilizer_index", range(4))
def test_fused_metal_stabilizer_matches_qulacs(
    x_type: bool,
    stabilizer_index: int,
) -> None:
    """Verify each fused stabilizer unitary reproduces its original gate sequence."""
    rng = np.random.default_rng(700 + 10 * int(x_type) + stabilizer_index)
    vector = rng.normal(size=1024) + 1j * rng.normal(size=1024)
    vector /= np.linalg.norm(vector)
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    positions = patch._get_Bp_position() if x_type else patch._get_As_position()

    state = QuantumState(10)
    state.load(vector)  # type: ignore[call-overload]  # qulacs's stub omits the ndarray overload of QuantumState.load
    circuit = QuantumCircuit(10)
    if x_type:
        circuit.add_H_gate(9)
    for data_qubit in positions[stabilizer_index]:
        if x_type:
            circuit.add_CNOT_gate(9, data_qubit)
        else:
            circuit.add_CNOT_gate(data_qubit, 9)
    if x_type:
        circuit.add_H_gate(9)
    circuit.update_quantum_state(state)

    actual = logical_rust.debug_metal_apply_stabilizer(
        vector,
        x_type,
        stabilizer_index,
    )
    np.testing.assert_allclose(actual, state.get_vector(), rtol=2.0e-6, atol=2.0e-8)


@pytest.mark.parametrize(
    ("theta", "resource_error_rate", "operation_error_rate", "seed"),
    [
        (0.01, 0.05, 0.0, 13579),
        (0.03, 0.05, 0.05, 24680),
        (0.05, 0.0, 0.05, 97531),
    ],
)
def test_metal_chunk_matches_cpu_rust_for_fixed_random_stream(
    theta: float,
    resource_error_rate: float,
    operation_error_rate: float,
    seed: int,
) -> None:
    """Verify CPU Rust and Metal produce identical counts for a fixed random stream."""
    alpha = logical._target_theta_to_physical_alpha(theta, path_length=3)
    arguments: dict[str, Any] = {
        "alpha": alpha,
        "resource_error_rate": resource_error_rate,
        "operation_error_rate": operation_error_rate,
        "shots": 20,
        "seed": seed,
        "qec_cycle_period": logical.QEC_CYCLE_PERIOD,
        "threads": 4,
    }

    expected = logical_rust.run_rust_chunk(**arguments)
    assert logical_rust.run_metal_chunk_legacy(**arguments) == expected
    assert logical_rust.run_metal_chunk(**arguments) == expected
    assert logical_rust.run_metal_chunk_batched(**arguments, batch_size=4) == expected


def test_metal_chunk_is_invariant_to_worker_scheduling() -> None:
    """Verify worker scheduling does not change any fixed-seed aggregate outcome."""
    alpha = logical._target_theta_to_physical_alpha(0.03, path_length=3)
    arguments: dict[str, Any] = {
        "alpha": alpha,
        "resource_error_rate": 0.05,
        "operation_error_rate": 0.05,
        "shots": 20,
        "seed": 24680,
        "qec_cycle_period": logical.QEC_CYCLE_PERIOD,
    }

    assert logical_rust.run_metal_chunk(**arguments, threads=1) == logical_rust.run_metal_chunk(
        **arguments,
        threads=12,
    )


def test_metal_repeated_bell_runs_frame_based_qec_without_noise() -> None:
    """Match CPU Rust when noiseless QEC precedes every repeated Bell parity."""
    arguments: dict[str, Any] = {
        "alpha": 0.0,
        "resource_error_rate": 0.0,
        "operation_error_rate": 0.0,
        "shots": 10,
        "seed": 86420,
        "threads": 2,
        "parity_rounds": 2,
        "qec_cycles_per_parity": 3,
    }

    expected = logical_rust.run_rust_repeated_bell_chunk(**arguments)

    assert expected == (10, 10, 0)
    assert logical_rust.run_metal_repeated_bell_chunk(**arguments) == expected


def test_metal_noisy_repeated_bell_is_invariant_to_batch_size() -> None:
    """Keep noisy QEC and corrected-parity counts fixed when shot grouping changes."""
    arguments: dict[str, Any] = {
        "alpha": 0.02,
        "resource_error_rate": 0.005,
        "operation_error_rate": 0.005,
        "shots": 20,
        "seed": 24680,
        "threads": 2,
        "parity_rounds": 2,
        "qec_cycles_per_parity": 3,
    }

    serial_counts = logical_rust.run_metal_repeated_bell_chunk(**arguments, batch_size=1)
    batched_counts = logical_rust.run_metal_repeated_bell_chunk(**arguments, batch_size=4)

    assert batched_counts == serial_counts
    projection_count, bell_accepted_count, singlet_count = batched_counts
    assert 0 <= singlet_count <= bell_accepted_count <= projection_count <= arguments["shots"]


def test_run_protocol_metal_backend_matches_chunk_counts() -> None:
    """Verify run_protocol converts Metal aggregate counts into public rates."""
    theta = 0.03
    shots = 20
    seed = 24680
    alpha = logical._target_theta_to_physical_alpha(theta, path_length=3)
    projection_count, target_count, x_minus_count = logical_rust.run_metal_chunk(
        alpha,
        0.05,
        0.05,
        shots,
        seed,
        logical.QEC_CYCLE_PERIOD,
        logical.METAL_WORKER_THREADS,
        readout_error_rate=logical.READOUT_ERROR_RATE,
        projection_error_rate=logical.PROJECTION_ERROR_RATE,
    )

    x_rate, target_rate, projection_rate = logical.run_protocol(
        theta=theta,
        p=0.05,
        n_iter=shots,
        operation_error_rate=0.05,
        backend="metal",
        seed=seed,
    )

    assert projection_rate == pytest.approx(projection_count / shots)
    assert target_rate == pytest.approx(target_count / shots)
    if target_count == 0:
        assert np.isnan(x_rate)
    else:
        assert x_rate == pytest.approx(x_minus_count / target_count)
