from __future__ import annotations

import numpy as np
import pytest

from multi_qubit_state import exact_protocol_quantities, target_state_vector
from multi_qubit_tr_a import estimate_tr_a_squared


ANGLE_MULTIPLIERS = [1.0, 1.4, 1.8]


def _state_with_one_orthogonal_population() -> tuple[np.ndarray, np.ndarray]:
    target = target_state_vector(0.08, ANGLE_MULTIPLIERS)
    seed_vector = np.zeros(8, dtype=np.complex128)
    seed_vector[-1] = 1.0
    orthogonal = seed_vector - target * np.vdot(target, seed_vector)
    orthogonal /= np.linalg.norm(orthogonal)
    rho = 0.9 * np.outer(target, target.conj()) + 0.1 * np.outer(
        orthogonal, orthogonal.conj()
    )
    return rho, target


def test_tr_a_pauli_identity_matches_the_density_matrix_definition() -> None:
    """Match the Pauli-sum expression for tr(A squared) to its direct matrix value."""
    rho, target = _state_with_one_orthogonal_population()
    exact = exact_protocol_quantities(rho, target)

    estimate = estimate_tr_a_squared(
        rho,
        target,
        shots_per_observable=50,
        blocks=1,
        seed=123,
    )

    assert estimate.exact_value == pytest.approx(exact.tr_a_squared, abs=1.0e-12)
    assert estimate.copies_used > 0
    assert estimate.standard_error > 0.0


def test_seeded_tr_a_estimate_tracks_the_orthogonal_block_purity() -> None:
    """Estimate the purity of a rank-one orthogonal block from Pauli samples."""
    rho, target = _state_with_one_orthogonal_population()

    estimate = estimate_tr_a_squared(
        rho,
        target,
        shots_per_observable=10_000,
        blocks=1,
        seed=789,
    )

    assert estimate.tr_a_squared_hat == pytest.approx(0.1**2, abs=4.0e-3)
