from pathlib import Path

import numpy as np
import pytest

from src.simulations.logical import logical_ver2
from src.simulations.logical.logical_ver2 import main


def _fake_sweep_result(theta_values: np.ndarray) -> logical_ver2.LogicalFlammiaLiuSweepResult:
    """Build a compact deterministic sweep result for plot-path tests."""
    size = theta_values.size
    zeros = np.zeros(size)
    errors = np.full(size, 1.0e-3)
    return logical_ver2.LogicalFlammiaLiuSweepResult(
        theta_over_pi=theta_values,
        bell_d_hat=zeros,
        bell_d_standard_errors=errors,
        bell_d_theory=zeros,
        coherence_c_squared_hat=zeros,
        coherence_c_squared_standard_errors=errors,
        coherence_c_squared_theory=zeros,
        true_infidelities=np.full(size, 1.0e-2),
        estimated_infidelities=np.full(size, 1.1e-2),
        infidelity_standard_errors=errors,
        flammia_liu_estimated_infidelities=np.full(size, 1.2e-2),
        flammia_liu_infidelity_standard_errors=errors,
        flammia_liu_estimates=(),
    )


def test_demo_updates_the_dfe_budget_when_protocol_shot_counts_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Derive the plotted DFE budget from the current Bell and Pauli shot settings."""
    theta_values = np.asarray([0.01, 0.03])
    received = {}
    monkeypatch.setattr(logical_ver2, "BELL_SHOTS", 20)
    monkeypatch.setattr(logical_ver2, "PAULI_SHOTS_PER_BASIS", 10)
    monkeypatch.setattr(logical_ver2, "OPERATION_ERROR_RATES", [0.0])

    def fake_operation_sweep(theta_over_pi_values, **kwargs):
        """Record the comparison budget and return deterministic plotting data."""
        received.update(kwargs)
        return {0.0: _fake_sweep_result(np.asarray(theta_over_pi_values, dtype=float))}

    monkeypatch.setattr(
        logical_ver2,
        "run_logical_flammia_liu_operation_sweep",
        fake_operation_sweep,
    )

    logical_ver2.run_logical_flammia_liu_sweep_demo(theta_values, output_dir=tmp_path)

    assert received["flammia_liu_total_raw_copies"] == 70
    assert len(list(tmp_path.glob("*.pdf"))) == 3
    assert len(list(tmp_path.glob("logical_fidelity_flammia_liu_*.pdf"))) == 1


def test_main_writes_the_log_inside_the_requested_output_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the logical DFE log beside the plots produced by the same run."""
    calls = []

    def fake_demo(*, output_dir):
        """Record the destination without running the expensive logical simulation."""
        calls.append(Path(output_dir))
        return {}

    monkeypatch.setattr(logical_ver2, "run_logical_flammia_liu_sweep_demo", fake_demo)

    returned = main(tmp_path)

    assert returned == tmp_path
    assert calls == [tmp_path]
    assert (tmp_path / logical_ver2.LOG_FILENAME).is_file()
