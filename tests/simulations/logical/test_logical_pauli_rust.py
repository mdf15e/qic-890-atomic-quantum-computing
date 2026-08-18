import math

import numpy as np
import pytest
from qulacs import QuantumCircuit, QuantumState
from qulacs.gate import RZ, Z, DepolarizingNoise

from src.models.surface_code import SurfaceCode
from src.simulations.logical import logical, logical_coherence, logical_rust


pytestmark = pytest.mark.skipif(
    not logical_rust.rust_backend_available(),
    reason="Rust logical PoC extension is not built.",
)


def _assert_statevectors_equal(actual: np.ndarray, expected: np.ndarray) -> None:
    """Assert two statevectors agree to floating-point precision."""
    np.testing.assert_allclose(actual, expected, rtol=1.0e-12, atol=2.0e-12)


def _qulacs_pauli_measurement_branch(
    alpha: float,
    z_error_mask: int,
    basis: str,
    forced_bits: list[int],
) -> tuple[float, np.ndarray, int]:
    """Compute the forced-outcome logical Pauli-measurement branch with explicit Qulacs collapse."""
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
            if probability_zero <= 0.0:
                return 0.0, state.get_vector(), 0
            vector[[index for index in range(vector.size) if index & (1 << 9)]] = 0.0
            vector /= math.sqrt(probability_zero)
            state.load(vector)  # type: ignore[call-overload]  # qulacs's stub omits the ndarray overload of QuantumState.load

    support = logical_coherence.logical_pauli_support(patch.d, basis)
    parity = 0
    for (qubit, pauli), forced_outcome in zip(support.items(), forced_bits, strict=True):
        circuit = QuantumCircuit(patch.n_qubit())
        if pauli == "X":
            circuit.add_H_gate(qubit)
        elif pauli == "Y":
            circuit.add_Sdag_gate(qubit)
            circuit.add_H_gate(qubit)
        circuit.update_quantum_state(state)

        vector = np.array(state.get_vector(), copy=True)
        mask = 1 << qubit
        probability_one = float(
            sum(abs(amplitude) ** 2 for index, amplitude in enumerate(vector) if index & mask)
        )
        probability = probability_one if forced_outcome == 1 else (1.0 - probability_one)
        branch_probability *= probability
        if probability <= 0.0:
            return 0.0, state.get_vector(), parity
        for index in range(vector.size):
            bit = 1 if index & mask else 0
            if bit != forced_outcome:
                vector[index] = 0.0
        vector /= math.sqrt(probability)
        state.load(vector)  # type: ignore[call-overload]  # qulacs's stub omits the ndarray overload of QuantumState.load
        parity ^= forced_outcome

    return branch_probability, state.get_vector(), parity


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


@pytest.mark.parametrize(
    ("basis", "z_error_mask", "forced_bits"),
    [
        ("X", 0b000, [0, 0, 0]),
        ("X", 0b101, [1, 0, 1]),
        ("Z", 0b000, [0, 1, 0]),
        ("Z", 0b111, [1, 1, 1]),
        ("Y", 0b000, [0, 0, 0, 0, 0]),
        ("Y", 0b010, [1, 0, 1, 0, 1]),
        ("Y", 0b111, [0, 1, 0, 1, 0]),
    ],
)
def test_rust_pauli_measurement_branch_matches_qulacs(
    basis: str,
    z_error_mask: int,
    forced_bits: list[int],
) -> None:
    """Verify Rust's forced-outcome Pauli branch reproduces an explicit Qulacs collapse."""
    alpha = 0.23
    expected_probability, expected_state, expected_parity = _qulacs_pauli_measurement_branch(
        alpha, z_error_mask, basis, forced_bits
    )
    rust_probability, rust_state, rust_parity = logical_rust.debug_pauli_measurement_branch(
        alpha, z_error_mask, basis, forced_bits
    )

    assert rust_probability == pytest.approx(expected_probability, rel=1.0e-12, abs=2.0e-12)
    assert rust_parity == expected_parity
    if expected_probability > 0.0:
        _assert_statevectors_equal(rust_state, expected_state)


def test_rust_pauli_chunk_is_reproducible_and_counts_are_nested() -> None:
    """Verify seeded Rust Pauli chunks are reproducible and preserve acceptance nesting."""
    alpha = logical._target_theta_to_physical_alpha(0.03, path_length=3)
    first = logical_rust.run_rust_pauli_chunk(alpha, 0.05, 0.0, "Y", 20, 24680, 4)
    second = logical_rust.run_rust_pauli_chunk(alpha, 0.05, 0.0, "Y", 20, 24680, 4)

    assert first == second
    projection_count, minus_count = first
    assert 0 <= minus_count <= projection_count <= 20


def test_estimate_logical_pauli_basis_rust_backend_matches_chunk_counts() -> None:
    """Verify estimate_logical_pauli_basis converts seeded Rust counts into public fields."""
    theta = 0.03
    shots = 20
    seed = 97531
    alpha = logical._target_theta_to_physical_alpha(theta, path_length=3)
    projection_count, minus_count = logical_rust.run_rust_pauli_chunk(
        alpha,
        0.05,
        0.0,
        "Z",
        shots,
        seed,
        logical.RUST_WORKER_THREADS,
        readout_error_rate=logical.READOUT_ERROR_RATE,
        projection_error_rate=logical.PROJECTION_ERROR_RATE,
    )

    estimate = logical.estimate_logical_pauli_basis(
        theta=theta,
        resource_error_rate=0.05,
        basis="Z",
        raw_attempts=shots,
        backend="rust",
        seed=seed,
    )

    assert estimate.projection_accepted_count == projection_count
    assert estimate.minus_count == minus_count


@pytest.mark.parametrize(
    ("basis", "operation_error_rate"),
    [("X", 0.0), ("Y", 0.0), ("Z", 0.0), ("Y", 0.05)],
)
def test_rust_and_python_pauli_statistics_are_compatible(
    basis: str,
    operation_error_rate: float,
) -> None:
    """Verify Python and Rust Pauli-branch output distributions overlap at high confidence."""
    theta = 0.03
    resource_error_rate = 0.05
    shots = 2000

    python_estimate = logical.estimate_logical_pauli_basis(
        theta=theta,
        resource_error_rate=resource_error_rate,
        operation_error_rate=operation_error_rate,
        basis=basis,
        raw_attempts=shots,
        backend="python",
    )
    rust_estimate = logical.estimate_logical_pauli_basis(
        theta=theta,
        resource_error_rate=resource_error_rate,
        operation_error_rate=operation_error_rate,
        basis=basis,
        raw_attempts=shots,
        backend="rust",
        seed=13579,
    )

    _assert_binomial_results_compatible(
        python_estimate.projection_accepted_count,
        shots,
        rust_estimate.projection_accepted_count,
        shots,
    )
    _assert_binomial_results_compatible(
        python_estimate.minus_count,
        python_estimate.projection_accepted_count,
        rust_estimate.minus_count,
        rust_estimate.projection_accepted_count,
    )
