from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import multi_qubit
from multi_qubit import (
    combine_bell_and_squared_distance,
    run_multi_qubit_sweep,
)
from multi_qubit_bell import BellEstimate
from multi_qubit_squared_distance import SquaredDistanceEstimate


def test_component_combiner_takes_the_median_after_adding_each_block() -> None:
    """Combine paired Bell and distance blocks before taking their median."""
    bell = BellEstimate(
        d_hat=0.4,
        block_values=(0.0, 0.4, 0.4),
        shots_per_block=100,
        copies_used=600,
        standard_error=0.01,
    )
    squared_distance = SquaredDistanceEstimate(
        h_hat=0.8,
        exact_value=0.0,
        block_values=(0.8, 0.0, 0.8),
        block_standard_errors=(0.02, 0.02, 0.02),
        shots_per_pauli=10,
        blocks=3,
        copies_used=1_890,
        standard_error=0.01,
    )

    estimate = combine_bell_and_squared_distance(bell, squared_distance)

    assert estimate.block_values == pytest.approx((0.4, 0.4, 0.8))
    assert estimate.infidelity_hat_raw == pytest.approx(0.4)
    assert estimate.infidelity_hat == pytest.approx(0.4)
    assert estimate.copies_used == 2_490
    assert estimate.infidelity_standard_error > 0.0


def test_small_sweep_runs_the_pauli_protocol_and_equal_copy_dfe() -> None:
    """Run the main estimator and assign exactly its copy count to DFE."""
    result = run_multi_qubit_sweep(
        [0.03],
        single_qubit_error_rate=0.001,
        cz_error_rate=0.005,
        bell_shots_per_block=200,
        pauli_shots_per_string=20,
        blocks=1,
        run_global_clifford=False,
        seed=123,
    )

    assert result.theta_over_pi.tolist() == [0.03]
    assert len(result.estimates) == 1
    assert np.isfinite(result.estimates[0].infidelity_hat)
    assert result.exact_quantities[0].infidelity > 0.0
    assert result.flammia_liu_estimates[0].copies_used == result.estimates[0].copies_used
    assert result.global_clifford_estimates is None
    assert result.global_clifford_flammia_liu_estimates is None


def test_disabled_global_clifford_path_never_calls_its_estimator(monkeypatch) -> None:
    """Skip every classical-shadow calculation when the configuration flag is false."""

    def fail_if_called(*args, **kwargs):
        raise AssertionError("The Global Clifford estimator should not run.")

    monkeypatch.setattr(
        multi_qubit,
        "estimate_squared_distance_global_clifford",
        fail_if_called,
    )

    run_multi_qubit_sweep(
        [0.03],
        bell_shots_per_block=20,
        pauli_shots_per_string=2,
        blocks=1,
        run_global_clifford=False,
        seed=123,
    )


def test_enabled_global_clifford_path_uses_its_own_equal_copy_dfe() -> None:
    """Run the optional estimator and match DFE to its distinct copy budget."""
    result = run_multi_qubit_sweep(
        [0.03],
        bell_shots_per_block=20,
        pauli_shots_per_string=2,
        blocks=1,
        run_global_clifford=True,
        global_clifford_snapshots_per_batch=10,
        seed=123,
    )

    assert result.global_clifford_estimates is not None
    assert result.global_clifford_flammia_liu_estimates is not None
    global_estimate = result.global_clifford_estimates[0]
    global_dfe = result.global_clifford_flammia_liu_estimates[0]
    assert global_dfe.copies_used == global_estimate.copies_used
    assert global_estimate.copies_used != result.estimates[0].copies_used


def test_enabling_global_clifford_does_not_change_the_main_random_samples() -> None:
    """Keep the Pauli and matched DFE results fixed when the optional path is enabled."""
    common_arguments: dict[str, Any] = {
        "theta_over_pi_values": [0.03],
        "bell_shots_per_block": 20,
        "pauli_shots_per_string": 2,
        "blocks": 1,
        "global_clifford_snapshots_per_batch": 10,
        "seed": 789,
    }

    disabled = run_multi_qubit_sweep(
        **common_arguments,
        run_global_clifford=False,
    )
    enabled = run_multi_qubit_sweep(
        **common_arguments,
        run_global_clifford=True,
    )

    disabled_estimate = disabled.estimates[0]
    enabled_estimate = enabled.estimates[0]
    assert disabled_estimate.bell.block_values == enabled_estimate.bell.block_values
    assert disabled_estimate.squared_distance.block_values == pytest.approx(
        enabled_estimate.squared_distance.block_values
    )
    assert disabled_estimate.block_values == pytest.approx(enabled_estimate.block_values)

    disabled_dfe = disabled.flammia_liu_estimates[0]
    enabled_dfe = enabled.flammia_liu_estimates[0]
    assert disabled_dfe.basis_counts == enabled_dfe.basis_counts
    assert disabled_dfe.fidelity_hat_raw == pytest.approx(enabled_dfe.fidelity_hat_raw)


def test_main_writes_three_plots_and_one_log_when_global_clifford_is_disabled(
    tmp_path,
    monkeypatch,
) -> None:
    """Keep the main outputs together while using only a tiny test run."""
    monkeypatch.setattr(multi_qubit, "THETA_OVER_PI_VALUES", [0.03])
    monkeypatch.setattr(multi_qubit, "BELL_SHOTS_PER_BLOCK", 20)
    monkeypatch.setattr(multi_qubit, "PAULI_SHOTS_PER_STRING", 2)
    monkeypatch.setattr(multi_qubit, "INDEPENDENT_ESTIMATION_BLOCKS", 1)
    monkeypatch.setattr(multi_qubit, "ERROR_RATES", [0.001, 0.002])
    monkeypatch.setattr(multi_qubit, "RANDOM_SEEDS", [101, 202])
    monkeypatch.setattr(multi_qubit, "RUN_GLOBAL_CLIFFORD", False)
    monkeypatch.setattr(multi_qubit, "OUTPUT_ROOT", tmp_path)

    multi_qubit.main()

    output_directories = list(tmp_path.glob("multi-qubit_*"))
    assert len(output_directories) == 1
    for error_rate in ("0.001", "0.002"):
        assert (
            len(list((output_directories[0] / f"error-{error_rate}" / "seed-101").glob("*.pdf")))
            == 3
        )
        assert (
            len(list((output_directories[0] / f"error-{error_rate}" / "seed-202").glob("*.pdf")))
            == 3
        )
    assert (output_directories[0] / "multi_qubit_run_log.txt").stat().st_size > 0


def test_main_adds_two_plots_when_global_clifford_is_enabled(
    tmp_path,
    monkeypatch,
) -> None:
    """Add the optional component and fidelity plots without replacing the main three."""
    monkeypatch.setattr(multi_qubit, "THETA_OVER_PI_VALUES", [0.03])
    monkeypatch.setattr(multi_qubit, "BELL_SHOTS_PER_BLOCK", 20)
    monkeypatch.setattr(multi_qubit, "PAULI_SHOTS_PER_STRING", 2)
    monkeypatch.setattr(multi_qubit, "INDEPENDENT_ESTIMATION_BLOCKS", 1)
    monkeypatch.setattr(multi_qubit, "ERROR_RATES", [0.003])
    monkeypatch.setattr(multi_qubit, "RANDOM_SEEDS", [303])
    monkeypatch.setattr(multi_qubit, "RUN_GLOBAL_CLIFFORD", True)
    monkeypatch.setattr(
        multi_qubit,
        "GLOBAL_CLIFFORD_SNAPSHOTS_PER_BATCH",
        10,
    )
    monkeypatch.setattr(multi_qubit, "OUTPUT_ROOT", tmp_path)

    multi_qubit.main()

    output_directories = list(tmp_path.glob("multi-qubit_*"))
    assert len(output_directories) == 1
    assert len(list((output_directories[0] / "error-0.003" / "seed-303").glob("*.pdf"))) == 5


@pytest.mark.parametrize("seeds", [[], [17, 17]])
def test_main_rejects_seed_lists_that_cannot_define_independent_runs(
    seeds,
    monkeypatch,
) -> None:
    """Reject empty and duplicate seed lists before creating an output directory."""
    monkeypatch.setattr(multi_qubit, "RANDOM_SEEDS", seeds)

    with pytest.raises(ValueError):
        multi_qubit.main()


@pytest.mark.parametrize(
    "error_rates",
    [[], [0.001, 0.001], [np.nan], [-0.001], [1.001]],
)
def test_main_rejects_invalid_error_rate_lists(error_rates, monkeypatch) -> None:
    """Reject error-rate lists that cannot specify distinct physical channels."""
    monkeypatch.setattr(multi_qubit, "ERROR_RATES", error_rates)

    with pytest.raises(ValueError):
        multi_qubit.main()
