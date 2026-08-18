from typing import Any

import pytest

from src.simulations.logical import logical, logical_rust


pytestmark = pytest.mark.skipif(
    not logical_rust.metal_backend_available(),
    reason="Apple Metal logical backend is unavailable.",
)


@pytest.mark.parametrize(
    ("theta", "resource_error_rate", "operation_error_rate", "basis", "seed"),
    [
        (0.01, 0.05, 0.0, "X", 13579),
        (0.03, 0.05, 0.05, "Y", 24680),
        (0.05, 0.0, 0.0, "Z", 97531),
    ],
)
def test_metal_pauli_chunk_matches_cpu_rust_for_fixed_random_stream(
    theta: float,
    resource_error_rate: float,
    operation_error_rate: float,
    basis: str,
    seed: int,
) -> None:
    """Verify CPU Rust and Metal produce identical Pauli counts for a fixed random stream."""
    alpha = logical._target_theta_to_physical_alpha(theta, path_length=3)
    arguments: dict[str, Any] = {
        "alpha": alpha,
        "resource_error_rate": resource_error_rate,
        "operation_error_rate": operation_error_rate,
        "basis": basis,
        "shots": 20,
        "seed": seed,
        "threads": 4,
        "readout_error_rate": 0.05 if basis in {"X", "Z"} else operation_error_rate,
    }

    expected = logical_rust.run_rust_pauli_chunk(**arguments)
    assert logical_rust.run_metal_pauli_chunk(**arguments) == expected


def test_metal_pauli_chunk_is_invariant_to_worker_scheduling() -> None:
    """Verify worker scheduling does not change any fixed-seed aggregate outcome."""
    alpha = logical._target_theta_to_physical_alpha(0.03, path_length=3)
    arguments: dict[str, Any] = {
        "alpha": alpha,
        "resource_error_rate": 0.05,
        "operation_error_rate": 0.0,
        "basis": "Y",
        "shots": 20,
        "seed": 24680,
    }

    assert logical_rust.run_metal_pauli_chunk(
        **arguments, threads=1
    ) == logical_rust.run_metal_pauli_chunk(**arguments, threads=12)


def test_estimate_logical_pauli_basis_metal_backend_matches_chunk_counts() -> None:
    """Verify estimate_logical_pauli_basis converts seeded Metal counts into public fields."""
    theta = 0.03
    shots = 20
    seed = 24680
    alpha = logical._target_theta_to_physical_alpha(theta, path_length=3)
    projection_count, minus_count = logical_rust.run_metal_pauli_chunk(
        alpha,
        0.05,
        0.0,
        "X",
        shots,
        seed,
        logical.METAL_WORKER_THREADS,
        readout_error_rate=logical.READOUT_ERROR_RATE,
        projection_error_rate=logical.PROJECTION_ERROR_RATE,
    )

    estimate = logical.estimate_logical_pauli_basis(
        theta=theta,
        resource_error_rate=0.05,
        basis="X",
        raw_attempts=shots,
        backend="metal",
        seed=seed,
    )

    assert estimate.projection_accepted_count == projection_count
    assert estimate.minus_count == minus_count
