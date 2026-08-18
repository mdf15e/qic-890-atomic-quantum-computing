from __future__ import annotations

import numpy as np
import pytest

from multi_qubit_bell import (
    estimate_antisymmetric_probability,
    exact_antisymmetric_probability,
    exact_antisymmetric_probability_from_circuit,
)
from multi_qubit_state import prepare_noisy_resource_density_matrix, target_state_vector


ANGLE_MULTIPLIERS = [1.0, 1.4, 1.8]


def test_ideal_bell_circuit_matches_the_global_swap_probability() -> None:
    """Match odd local-singlet parity to the global antisymmetric probability."""
    rho = prepare_noisy_resource_density_matrix(
        0.03 * np.pi,
        ANGLE_MULTIPLIERS,
        single_qubit_error_rate=0.02,
        cz_error_rate=0.03,
    )

    circuit_probability = exact_antisymmetric_probability_from_circuit(rho)
    swap_probability = exact_antisymmetric_probability(rho)

    assert circuit_probability == pytest.approx(swap_probability, abs=1.0e-12)


def test_noiseless_identical_copies_never_enter_the_antisymmetric_branch() -> None:
    """Observe zero antisymmetric outcomes for a pure target in a short ideal run."""
    theta = 0.03 * np.pi
    target = target_state_vector(theta, ANGLE_MULTIPLIERS)
    rho = np.outer(target, target.conj())

    estimate = estimate_antisymmetric_probability(
        rho,
        shots_per_block=40,
        blocks=3,
        seed=123,
    )

    assert estimate.d_hat == 0.0
    assert estimate.block_values == (0.0, 0.0, 0.0)
    assert estimate.copies_used == 240
    assert estimate.standard_error == 0.0


def test_bell_estimator_rejects_an_even_number_of_blocks() -> None:
    """Require an odd block count so the median is uniquely defined."""
    target = target_state_vector(0.1, ANGLE_MULTIPLIERS)

    with pytest.raises(ValueError, match="positive odd"):
        estimate_antisymmetric_probability(
            np.outer(target, target.conj()),
            shots_per_block=10,
            blocks=2,
            seed=1,
        )
