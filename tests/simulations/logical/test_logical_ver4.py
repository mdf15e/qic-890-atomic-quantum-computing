from __future__ import annotations

from functools import partial

import numpy as np

from src.simulations.logical import logical_ver4


def test_accelerated_backends_enable_katsuda_projection() -> None:
    """Verify every accelerated ver4 entry point selects the hook-safe projection schedule."""
    runners = (
        logical_ver4.run_rust_chunk,
        logical_ver4.run_metal_chunk,
        logical_ver4.run_rust_pauli_chunk,
        logical_ver4.run_metal_pauli_chunk,
    )

    for runner in runners:
        assert isinstance(runner, partial)
        assert runner.keywords == {
            "hook_safe_projection": True,
            "projection_rounds": logical_ver4.PROJECTION_ROUNDS,
        }


def test_ver4_uses_a_distinct_output_directory_prefix(monkeypatch, tmp_path) -> None:
    """Verify ver4 results cannot overwrite output directories produced by logical.py."""
    monkeypatch.chdir(tmp_path)

    output_directory = logical_ver4._timestamped_logical_output_dir()

    assert output_directory.name.startswith("logical_ver4_")
    assert output_directory.is_dir()


def test_projection_error_rate_list_drives_every_noise_combination(monkeypatch) -> None:
    """Verify the outer sweep runs every configured projection and operation error pair."""
    calls: list[float] = []
    placeholder = logical_ver4.LogicalFidelitySweepResult(
        theta_over_pi=np.array([0.01]),
        bell_d_hat=np.array([0.0]),
        bell_d_standard_errors=np.array([0.0]),
        bell_d_theory=np.array([0.0]),
        coherence_c_squared_hat=np.array([0.0]),
        coherence_c_squared_standard_errors=np.array([0.0]),
        coherence_c_squared_theory=np.array([0.0]),
        true_infidelities=np.array([0.0]),
        estimated_infidelities=np.array([0.0]),
        infidelity_standard_errors=np.array([0.0]),
        flammia_liu_estimated_infidelities=np.array([0.0]),
        flammia_liu_infidelity_standard_errors=np.array([0.0]),
    )

    def fake_operation_sweep(*args, projection_error_rate, operation_error_rates, **kwargs):
        calls.append(projection_error_rate)
        return {operation_error_rate: placeholder for operation_error_rate in operation_error_rates}

    monkeypatch.setattr(
        logical_ver4,
        "run_logical_fidelity_operation_sweep",
        fake_operation_sweep,
    )

    results = logical_ver4.run_logical_fidelity_noise_sweep(
        [0.01],
        operation_error_rates=[0.0, 0.003],
        projection_error_rates=[0.0, 0.005],
    )

    assert calls == [0.0, 0.005]
    assert set(results) == {(0.0, 0.0), (0.0, 0.003), (0.005, 0.0), (0.005, 0.003)}
