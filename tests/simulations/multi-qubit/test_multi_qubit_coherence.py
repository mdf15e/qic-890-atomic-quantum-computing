from __future__ import annotations

import numpy as np
import pytest

from multi_qubit_coherence import estimate_coherence_squared
from multi_qubit_state import exact_protocol_quantities, target_state_vector


ANGLE_MULTIPLIERS = [1.0, 1.4, 1.8]


def _state_with_target_coherence() -> tuple[np.ndarray, np.ndarray]:
    target = target_state_vector(0.09, ANGLE_MULTIPLIERS)
    seed_vector = np.zeros(8, dtype=np.complex128)
    seed_vector[0] = 1.0
    orthogonal = seed_vector - target * np.vdot(target, seed_vector)
    orthogonal /= np.linalg.norm(orthogonal)
    rho = (
        0.9 * np.outer(target, target.conj())
        + 0.1 * np.outer(orthogonal, orthogonal.conj())
        + 0.05 * np.outer(target, orthogonal.conj())
        + 0.05 * np.outer(orthogonal, target.conj())
    )
    return rho, target


def test_coherence_pauli_identity_matches_the_density_matrix_definition() -> None:
    """Match the Pauli-sum expression for coherence to its direct matrix value."""
    rho, target = _state_with_target_coherence()
    exact = exact_protocol_quantities(rho, target)

    estimate = estimate_coherence_squared(
        rho,
        target,
        shots_per_observable=50,
        blocks=1,
        seed=123,
    )

    assert estimate.exact_value == pytest.approx(exact.coherence_squared, abs=1.0e-12)
    assert estimate.copies_used > 0
    assert estimate.standard_error > 0.0


def test_seeded_coherence_estimate_tracks_a_nonzero_coherence_term() -> None:
    """Estimate a nonzero coherence norm with independent finite-shot batches."""
    rho, target = _state_with_target_coherence()

    estimate = estimate_coherence_squared(
        rho,
        target,
        shots_per_observable=10_000,
        blocks=1,
        seed=456,
    )

    assert estimate.coherence_squared_hat == pytest.approx(0.05**2, abs=2.5e-3)
