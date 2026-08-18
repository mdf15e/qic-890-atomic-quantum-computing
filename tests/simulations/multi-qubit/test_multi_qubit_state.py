from __future__ import annotations

import numpy as np
import pytest

from multi_qubit_state import (
    exact_protocol_quantities,
    prepare_noisy_resource_density_matrix,
    target_state_vector,
)


ANGLE_MULTIPLIERS = [1.0, 1.4, 1.8]


def test_noiseless_preparation_matches_the_ideal_target() -> None:
    """Prepare exactly the target pure state when both depolarizing rates vanish."""
    theta = 0.03 * np.pi
    target = target_state_vector(theta, ANGLE_MULTIPLIERS)
    rho = prepare_noisy_resource_density_matrix(
        theta,
        ANGLE_MULTIPLIERS,
        single_qubit_error_rate=0.0,
        cz_error_rate=0.0,
    )

    np.testing.assert_allclose(rho, np.outer(target, target.conj()), atol=1.0e-12)


def test_depolarizing_preparation_returns_a_valid_mixed_state() -> None:
    """Produce a Hermitian, normalized, positive density matrix under both noise channels."""
    rho = prepare_noisy_resource_density_matrix(
        0.04 * np.pi,
        ANGLE_MULTIPLIERS,
        single_qubit_error_rate=0.01,
        cz_error_rate=0.02,
    )

    np.testing.assert_allclose(rho, rho.conj().T, atol=1.0e-12)
    assert np.trace(rho) == pytest.approx(1.0)
    assert np.linalg.eigvalsh(rho).min() >= -1.0e-12
    assert np.real(np.trace(rho @ rho)) < 1.0


def test_exact_terms_reconstruct_the_infidelity_identity() -> None:
    """Reconstruct epsilon directly from d-minus and the squared distance."""
    theta = 0.02 * np.pi
    target = target_state_vector(theta, ANGLE_MULTIPLIERS)
    rho = prepare_noisy_resource_density_matrix(
        theta,
        ANGLE_MULTIPLIERS,
        single_qubit_error_rate=0.01,
        cz_error_rate=0.02,
    )

    quantities = exact_protocol_quantities(rho, target)

    assert quantities.infidelity == pytest.approx(
        quantities.d_minus + 0.5 * quantities.squared_distance,
        abs=1.0e-12,
    )


def test_preparation_rejects_an_invalid_noise_probability() -> None:
    """Reject depolarizing probabilities outside the physical unit interval."""
    with pytest.raises(ValueError, match="single_qubit_error_rate"):
        prepare_noisy_resource_density_matrix(
            0.1,
            ANGLE_MULTIPLIERS,
            single_qubit_error_rate=1.1,
            cz_error_rate=0.0,
        )
