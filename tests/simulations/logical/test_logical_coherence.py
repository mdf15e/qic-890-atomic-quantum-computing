import numpy as np
import pytest
from qulacs import QuantumState
from qulacs.gate import DepolarizingNoise, X, Y, Z

from src.models.surface_code import SurfaceCode
from src.simulations.logical.logical_coherence import (
    LogicalPauliEstimate,
    combine_logical_pauli_estimates,
    logical_pauli_support,
    measure_logical_pauli_parity,
)


@pytest.mark.parametrize(
    ("basis", "expected"),
    [
        ("X", {0: "X", 3: "X", 6: "X"}),
        ("Z", {0: "Z", 1: "Z", 2: "Z"}),
        ("Y", {0: "Y", 1: "Z", 2: "Z", 3: "X", 6: "X"}),
    ],
)
def test_logical_pauli_support_matches_the_d3_operator_strings(
    basis: str,
    expected: dict[int, str],
) -> None:
    """Construct the standard d=3 logical X, Y, and Z representatives."""
    assert logical_pauli_support(3, basis) == expected


def test_logical_pauli_support_rejects_an_unknown_basis() -> None:
    """Reject logical measurement labels outside the Pauli bases."""
    with pytest.raises(ValueError, match="basis must be one of"):
        logical_pauli_support(3, "A")


def test_logical_x_measurement_returns_plus_on_prepared_logical_plus() -> None:
    """Measure the circuit-prepared logical plus state as logical X equals plus one."""
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    state = QuantumState(patch.n_qubit())
    patch.prepare_logical_plus_by_circuit(state, p=0.0)

    minus_bit = measure_logical_pauli_parity(patch, state, "X")

    assert minus_bit == 0


def test_logical_x_measurement_readout_error_flips_the_reported_logical_parity() -> None:
    """Flip every physical readout bit and report the opposite logical-X parity."""
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    state = QuantumState(patch.n_qubit())
    patch.prepare_logical_plus_by_circuit(state, p=0.0)

    minus_bit = measure_logical_pauli_parity(
        patch,
        state,
        "X",
        readout_error_rate=1.0,
    )

    assert minus_bit == 1


def test_logical_x_measurement_corrects_one_physical_z_error() -> None:
    """Decode one physical Z error before a destructive logical-X measurement."""
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    state = QuantumState(patch.n_qubit())
    patch.prepare_logical_plus_by_circuit(state, p=0.0)
    Z(0).update_quantum_state(state)

    minus_bit = measure_logical_pauli_parity(patch, state, "X")

    assert minus_bit == 0


def test_logical_z_measurement_returns_plus_on_prepared_logical_zero() -> None:
    """Measure the circuit-prepared logical zero state as logical Z equals plus one."""
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    state = QuantumState(patch.n_qubit())
    patch.prepare_logical_zero_by_circuit(state, p=0.0)

    minus_bit = measure_logical_pauli_parity(patch, state, "Z")

    assert minus_bit == 0


def test_logical_z_measurement_corrects_one_physical_x_error() -> None:
    """Decode one physical X error before a destructive logical-Z measurement."""
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    state = QuantumState(patch.n_qubit())
    patch.prepare_logical_zero_by_circuit(state, p=0.0)
    X(0).update_quantum_state(state)

    minus_bit = measure_logical_pauli_parity(patch, state, "Z")

    assert minus_bit == 0


def test_logical_y_measurement_returns_plus_on_a_projected_y_eigenstate() -> None:
    """Measure a state projected into the positive logical-Y eigenspace as plus one."""
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    plus_state = QuantumState(patch.n_qubit())
    patch.prepare_logical_plus_by_circuit(plus_state, p=0.0)
    y_applied = plus_state.copy()
    for local_qubit, pauli in logical_pauli_support(3, "Y").items():
        {"X": X, "Y": Y, "Z": Z}[pauli](local_qubit).update_quantum_state(y_applied)
    y_plus_vector = plus_state.get_vector() + y_applied.get_vector()
    y_plus_vector /= np.linalg.norm(y_plus_vector)
    state = QuantumState(patch.n_qubit())
    state.load(y_plus_vector)

    minus_bit = measure_logical_pauli_parity(patch, state, "Y")

    assert minus_bit == 0


def test_logical_y_measurement_readout_error_flips_the_reported_logical_parity() -> None:
    """Flip every physical Y-string readout bit and report the opposite logical parity."""
    patch = SurfaceCode(d=3, noise_model=DepolarizingNoise)
    plus_state = QuantumState(patch.n_qubit())
    patch.prepare_logical_plus_by_circuit(plus_state, p=0.0)
    y_applied = plus_state.copy()
    for local_qubit, pauli in logical_pauli_support(3, "Y").items():
        {"X": X, "Y": Y, "Z": Z}[pauli](local_qubit).update_quantum_state(y_applied)
    y_plus_vector = plus_state.get_vector() + y_applied.get_vector()
    y_plus_vector /= np.linalg.norm(y_plus_vector)
    state = QuantumState(patch.n_qubit())
    state.load(y_plus_vector)

    minus_bit = measure_logical_pauli_parity(
        patch,
        state,
        "Y",
        readout_error_rate=1.0,
    )

    assert minus_bit == 1


def test_logical_pauli_combiner_reconstructs_coherence_and_copy_counts() -> None:
    """Combine accepted logical Pauli counts and retain raw preparation overhead."""
    x = LogicalPauliEstimate("X", raw_attempts=20, projection_accepted_count=10, minus_count=2)
    y = LogicalPauliEstimate("Y", raw_attempts=30, projection_accepted_count=10, minus_count=3)
    z = LogicalPauliEstimate("Z", raw_attempts=40, projection_accepted_count=10, minus_count=4)

    estimate = combine_logical_pauli_estimates(x, y, z, theta=0.2)

    assert estimate.raw_copies_used == 90
    assert estimate.accepted_copies_used == 30
    assert estimate.coherence.x.mean == pytest.approx(0.6)
    assert np.isfinite(estimate.coherence.coherence_squared_unbiased)


def test_logical_pauli_combiner_requires_two_accepted_shots_per_basis() -> None:
    """Reject coherence reconstruction when a basis has fewer than two accepted states."""
    x = LogicalPauliEstimate("X", raw_attempts=10, projection_accepted_count=1, minus_count=0)
    y = LogicalPauliEstimate("Y", raw_attempts=10, projection_accepted_count=2, minus_count=0)
    z = LogicalPauliEstimate("Z", raw_attempts=10, projection_accepted_count=2, minus_count=0)

    with pytest.raises(ValueError, match="at least two accepted"):
        combine_logical_pauli_estimates(x, y, z, theta=0.2)
