from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.simulations.logical import logical_repeated_bell_ver2
from src.simulations.logical.logical_flammia_liu import LogicalFlammiaLiuEstimate


def _fake_dfe_estimate(raw_copy_budget: int = 70) -> LogicalFlammiaLiuEstimate:
    """Build deterministic logical DFE data for comparison orchestration tests."""
    return LogicalFlammiaLiuEstimate(
        basis_estimates={},
        raw_attempts_by_basis={"X": raw_copy_budget, "Y": 0, "Z": 0},
        accepted_copies_by_basis={"X": raw_copy_budget - 10, "Y": 0, "Z": 0},
        minus_counts_by_basis={"X": 1, "Y": 0, "Z": 0},
        raw_copy_budget=raw_copy_budget,
        fidelity_hat_raw=0.98,
        fidelity_hat_physical=0.98,
        infidelity_hat=0.02,
        infidelity_standard_error=0.003,
        backend="rust",
    )


def _fake_sweep_result(
    theta_values: np.ndarray,
) -> logical_repeated_bell_ver2.RepeatedLogicalFlammiaLiuSweepResult:
    """Build compact repeated-Bell and DFE data for plot-path tests."""
    size = theta_values.size
    zeros = np.zeros(size)
    errors = np.full(size, 1.0e-3)
    return logical_repeated_bell_ver2.RepeatedLogicalFlammiaLiuSweepResult(
        theta_over_pi=theta_values,
        bell_d_hat=zeros,
        bell_d_standard_errors=errors,
        bell_projection_pass_rates=np.full(size, 0.5),
        repeated_bell_acceptance_rates=np.full(size, 0.9),
        bell_d_theory=zeros,
        coherence_c_squared_hat=zeros,
        coherence_c_squared_standard_errors=errors,
        coherence_c_squared_theory=zeros,
        true_infidelities=np.full(size, 1.0e-2),
        estimated_infidelities=np.full(size, 1.1e-2),
        infidelity_standard_errors=errors,
        flammia_liu_estimated_infidelities=np.full(size, 2.0e-2),
        flammia_liu_infidelity_standard_errors=errors,
        flammia_liu_estimates=(),
    )


def test_sweep_uses_repeated_bell_and_shared_dfe_with_the_same_raw_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compare repeated Bell with the shared DFE estimator without running tomography."""
    repeated_calls = []
    dfe_calls = []

    def fake_repeated_estimator(**kwargs):
        """Return deterministic repeated-Bell data while recording its configuration."""
        repeated_calls.append(kwargs)
        return SimpleNamespace(
            bell=SimpleNamespace(
                d_hat=0.01,
                bell=object(),
                projection_pass_rate=0.5,
                bell_measurement_acceptance_rate_given_projection=0.9,
            ),
            coherence=SimpleNamespace(coherence=SimpleNamespace(coherence_squared_unbiased=0.001)),
            fidelity=SimpleNamespace(infidelity_hat=0.011, used_bias_correction=True),
        )

    def fake_dfe_estimator(**kwargs):
        """Return deterministic DFE data while recording the matched raw-copy budget."""
        dfe_calls.append(kwargs)
        return _fake_dfe_estimate(kwargs["total_raw_copies"])

    monkeypatch.setattr(
        logical_repeated_bell_ver2.logical_repeated_bell,
        "estimate_repeated_logical_fidelity",
        fake_repeated_estimator,
    )
    monkeypatch.setattr(
        logical_repeated_bell_ver2,
        "estimate_logical_flammia_liu_fidelity",
        fake_dfe_estimator,
    )
    monkeypatch.setattr(logical_repeated_bell_ver2, "estimate_bell_d_standard_error", lambda _: 0.1)
    monkeypatch.setattr(
        logical_repeated_bell_ver2,
        "estimate_coherence_squared_standard_error",
        lambda *_args, **_kwargs: 0.2,
    )
    monkeypatch.setattr(
        logical_repeated_bell_ver2,
        "estimate_infidelity_standard_error",
        lambda *_args, **_kwargs: 0.3,
    )

    result = logical_repeated_bell_ver2.run_repeated_logical_flammia_liu_sweep(
        [0.03],
        operation_error_rate=0.005,
        bell_raw_attempts=20,
        pauli_raw_attempts_per_basis=10,
        parity_rounds=3,
        qec_cycles_per_parity=2,
        metal_batch_size=2,
        bell_backend="metal",
        coherence_backend="rust",
        flammia_liu_backend="rust",
        seed=24680,
    )

    assert len(repeated_calls) == 1
    assert repeated_calls[0]["parity_rounds"] == 3
    assert repeated_calls[0]["qec_cycles_per_parity"] == 2
    assert repeated_calls[0]["metal_batch_size"] == 2
    assert repeated_calls[0]["bell_backend"] == "metal"
    assert repeated_calls[0]["coherence_backend"] == "rust"
    assert len(dfe_calls) == 1
    assert dfe_calls[0]["total_raw_copies"] == 70
    assert dfe_calls[0]["operation_error_rate"] == pytest.approx(0.005)
    assert dfe_calls[0]["backend"] == "rust"
    assert result.estimated_infidelities == pytest.approx([0.011])
    assert result.flammia_liu_estimated_infidelities == pytest.approx([0.02])
    assert result.repeated_bell_acceptance_rates == pytest.approx([0.9])


def test_demo_saves_bell_coherence_and_dfe_comparison_figures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Save all three repeated-Bell figures without creating tomography output."""
    theta_values = np.asarray([0.01, 0.03])
    received = {}

    def fake_operation_sweep(theta_over_pi_values, **kwargs):
        """Record the comparison budget and return deterministic plotting data."""
        received.update(kwargs)
        return {0.0: _fake_sweep_result(np.asarray(theta_over_pi_values, dtype=float))}

    monkeypatch.setattr(
        logical_repeated_bell_ver2,
        "run_repeated_logical_flammia_liu_operation_sweep",
        fake_operation_sweep,
    )

    logical_repeated_bell_ver2.run_repeated_logical_flammia_liu_sweep_demo(
        theta_values,
        operation_error_rates=[0.0],
        bell_raw_attempts=20,
        pauli_raw_attempts_per_basis=10,
        output_dir=tmp_path,
    )

    assert received["flammia_liu_total_raw_copies"] == 70
    assert len(list(tmp_path.glob("*.pdf"))) == 3
    assert len(list(tmp_path.glob("logical_repeated_fidelity_flammia_liu_*.pdf"))) == 1


def test_operation_noise_summary_propagates_the_mean_standard_errors() -> None:
    """Average infidelity bias over angles and propagate independent standard errors."""
    theta_values = np.asarray([0.01, 0.03])
    noiseless = _fake_sweep_result(theta_values)
    noisy = _fake_sweep_result(theta_values)

    summary = logical_repeated_bell_ver2.summarize_operation_noise_bias(
        {0.005: noisy, 0.0: noiseless}
    )

    assert summary.operation_error_rates == pytest.approx([0.0, 0.005])
    assert summary.repeated_bell_biases == pytest.approx([0.001, 0.001])
    assert summary.flammia_liu_biases == pytest.approx([0.01, 0.01])
    assert summary.repeated_bell_standard_errors == pytest.approx([1.0e-3 / np.sqrt(2.0)] * 2)
    assert summary.flammia_liu_standard_errors == pytest.approx([1.0e-3 / np.sqrt(2.0)] * 2)


def test_operation_noise_scaling_plot_stays_inside_the_requested_directory(
    tmp_path: Path,
) -> None:
    """Save the operation-noise bias comparison with fitted linear slopes."""
    summary = logical_repeated_bell_ver2.OperationNoiseBiasSummary(
        operation_error_rates=np.asarray([0.0, 0.002, 0.004]),
        repeated_bell_biases=np.asarray([0.0, 0.005, 0.010]),
        repeated_bell_standard_errors=np.full(3, 5.0e-4),
        flammia_liu_biases=np.asarray([0.0, 0.009, 0.018]),
        flammia_liu_standard_errors=np.full(3, 1.0e-3),
    )
    output_path = tmp_path / "operation-noise-scaling.pdf"

    returned = logical_repeated_bell_ver2.save_operation_noise_bias_scaling_plot(
        summary,
        output_path,
        resource_error_rate=0.005,
    )

    assert returned == output_path
    assert output_path.is_file()


def test_demo_adds_one_scaling_figure_for_multiple_operation_error_rates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Add one aggregate bias plot without replacing the per-rate diagnostic figures."""
    theta_values = np.asarray([0.01, 0.03])

    def fake_operation_sweep(theta_over_pi_values, **_kwargs):
        """Return two operation-error results for aggregate plotting."""
        result = _fake_sweep_result(np.asarray(theta_over_pi_values, dtype=float))
        return {0.0: result, 0.005: result}

    monkeypatch.setattr(
        logical_repeated_bell_ver2,
        "run_repeated_logical_flammia_liu_operation_sweep",
        fake_operation_sweep,
    )

    logical_repeated_bell_ver2.run_repeated_logical_flammia_liu_sweep_demo(
        theta_values,
        operation_error_rates=[0.0, 0.005],
        bell_raw_attempts=20,
        pauli_raw_attempts_per_basis=10,
        output_dir=tmp_path,
    )

    assert len(list(tmp_path.glob("*.pdf"))) == 7
    assert len(list(tmp_path.glob("logical_repeated_operation_noise_bias_scaling_*.pdf"))) == 1


def test_main_writes_the_log_beside_the_repeated_bell_dfe_figures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep one direct run's repeated-Bell DFE log and figures in the same directory."""
    calls = []

    def fake_demo(*args, **kwargs):
        """Record command-line settings without running the expensive logical simulation."""
        calls.append((args, kwargs))
        return {}

    monkeypatch.setattr(
        logical_repeated_bell_ver2,
        "run_repeated_logical_flammia_liu_sweep_demo",
        fake_demo,
    )

    returned = logical_repeated_bell_ver2.main(
        [
            "--theta-over-pi",
            "0.03",
            "--operation-p",
            "0.0",
            "--bell-shots",
            "20",
            "--pauli-shots",
            "10",
            "--qec-cycles-per-parity",
            "2",
            "--metal-batch-size",
            "2",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert returned == tmp_path
    assert calls[0][1]["bell_raw_attempts"] == 20
    assert calls[0][1]["pauli_raw_attempts_per_basis"] == 10
    assert calls[0][1]["qec_cycles_per_parity"] == 2
    assert calls[0][1]["metal_batch_size"] == 2
    assert (tmp_path / logical_repeated_bell_ver2.LOG_FILENAME).is_file()
