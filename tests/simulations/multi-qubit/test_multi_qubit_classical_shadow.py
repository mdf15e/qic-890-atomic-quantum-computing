from __future__ import annotations

from math import comb

import numpy as np
import pytest

from multi_qubit_classical_shadow import (
    EXPECTED_STABILIZER_STATE_COUNT,
    classical_shadow_snapshot,
    estimate_independent_batch_inner_product_variance,
    estimate_squared_distance_global_clifford,
    global_clifford_outcome_probabilities,
    stabilizer_state_vectors,
)
from multi_qubit_state import target_state_vector


ANGLE_MULTIPLIERS = [1.0, 1.4, 1.8]


def _mixed_entangled_state() -> tuple[np.ndarray, np.ndarray]:
    target = target_state_vector(0.09, ANGLE_MULTIPLIERS)
    orthogonal_seed = np.zeros(8, dtype=np.complex128)
    orthogonal_seed[3] = 1.0
    orthogonal = orthogonal_seed - target * np.vdot(target, orthogonal_seed)
    orthogonal /= np.linalg.norm(orthogonal)
    rho = 0.75 * np.outer(target, target.conj()) + 0.25 * np.outer(
        orthogonal,
        orthogonal.conj(),
    )
    return rho, target


def test_clifford_orbit_contains_every_three_qubit_stabilizer_state() -> None:
    """Enumerate the complete three-qubit stabilizer orbit without duplicates."""
    states = stabilizer_state_vectors()

    assert states.shape == (EXPECTED_STABILIZER_STATE_COUNT, 8)
    np.testing.assert_allclose(
        np.sum(np.abs(states) ** 2, axis=1),
        np.ones(EXPECTED_STABILIZER_STATE_COUNT),
        atol=1.0e-12,
    )


def test_stabilizer_orbit_obeys_the_projective_two_design_identities() -> None:
    """Verify the first two moments required by the global Clifford inverse map."""
    dimension = 8
    states = stabilizer_state_vectors()
    projectors = np.einsum("si,sj->sij", states, states.conj(), optimize=True)
    first_moment = np.mean(projectors, axis=0)
    second_moment = (
        np.einsum(
            "sij,skl->ikjl",
            projectors,
            projectors,
            optimize=True,
        ).reshape(dimension**2, dimension**2)
        / states.shape[0]
    )
    swap = np.zeros((dimension**2, dimension**2))
    for first in range(dimension):
        for second in range(dimension):
            swap[first * dimension + second, second * dimension + first] = 1.0

    np.testing.assert_allclose(
        first_moment,
        np.eye(dimension) / dimension,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        second_moment,
        (np.eye(dimension**2) + swap) / (dimension * (dimension + 1)),
        atol=1.0e-12,
    )


def test_global_clifford_snapshot_is_hermitian_with_unit_trace() -> None:
    """Verify the inverse measurement map for one stabilizer outcome."""
    snapshot = classical_shadow_snapshot(stabilizer_state_vectors()[17])

    np.testing.assert_allclose(snapshot, snapshot.conj().T, atol=1.0e-12)
    assert np.trace(snapshot) == pytest.approx(1.0)


def test_exact_snapshot_average_recovers_an_entangled_mixed_state() -> None:
    """Recover rho from the exact outcome distribution of the global ensemble."""
    rho, _ = _mixed_entangled_state()
    states = stabilizer_state_vectors()
    probabilities = global_clifford_outcome_probabilities(rho)
    projectors = np.einsum("si,sj->sij", states, states.conj(), optimize=True)
    average_snapshot = 9.0 * np.einsum(
        "s,sij->ij", probabilities, projectors, optimize=True
    ) - np.eye(8)

    np.testing.assert_allclose(average_snapshot, rho, atol=2.0e-11)


def test_inner_product_variance_estimator_has_the_required_correction() -> None:
    """Match the exact variance after averaging over every pair of scalar batches."""
    samples = 4
    plus_probability = 0.65
    mean = 2.0 * plus_probability - 1.0
    mean_variance = (1.0 - mean**2) / samples
    exact_variance = mean_variance**2 + 2.0 * mean**2 * mean_variance
    expected_estimate = 0.0

    batch_statistics = []
    for plus_count in range(samples + 1):
        probability = (
            comb(samples, plus_count)
            * plus_probability**plus_count
            * (1.0 - plus_probability) ** (samples - plus_count)
        )
        batch_mean = (2.0 * plus_count - samples) / samples
        sample_variance = samples * (1.0 - batch_mean**2) / (samples - 1)
        batch_statistics.append((probability, batch_mean, sample_variance))

    for first_probability, first_mean, first_variance in batch_statistics:
        for second_probability, second_mean, second_variance in batch_statistics:
            variance_estimate = estimate_independent_batch_inner_product_variance(
                np.array([first_mean]),
                np.array([[first_variance]]),
                np.array([second_mean]),
                np.array([[second_variance]]),
                samples_per_batch=samples,
            )
            expected_estimate += first_probability * second_probability * variance_estimate

    assert expected_estimate == pytest.approx(exact_variance, abs=1.0e-14)


def test_seeded_global_estimator_tracks_the_squared_distance_and_copy_count() -> None:
    """Estimate h reproducibly from two independent shadow batches per block."""
    rho, target = _mixed_entangled_state()

    first = estimate_squared_distance_global_clifford(
        rho,
        target,
        snapshots_per_batch=20_000,
        blocks=3,
        seed=123,
    )
    second = estimate_squared_distance_global_clifford(
        rho,
        target,
        snapshots_per_batch=20_000,
        blocks=3,
        seed=123,
    )

    assert first == second
    assert first.h_hat == pytest.approx(first.exact_value, abs=0.03)
    assert first.copies_used == 2 * 20_000 * 3
    assert first.standard_error > 0.0


def test_global_estimator_rejects_invalid_sampling_parameters() -> None:
    """Reject an undefined covariance estimate and a nonunique block median."""
    rho, target = _mixed_entangled_state()

    with pytest.raises(ValueError, match="at least two"):
        estimate_squared_distance_global_clifford(
            rho,
            target,
            snapshots_per_batch=1,
            blocks=1,
            seed=1,
        )
    with pytest.raises(ValueError, match="positive odd"):
        estimate_squared_distance_global_clifford(
            rho,
            target,
            snapshots_per_batch=2,
            blocks=2,
            seed=1,
        )
